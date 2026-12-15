"""End-to-end exact-pixel partial-screen PSE analysis pipeline (`vdcoreps/pipeline.py`).

Implements:
  - `(2-a)`: `base`-only streaming pipeline (no `safe`/`hold` buffers or guided RGB frame buffering).
  - `(3-a)`: Exact-pixel core masks (`W_t in {0, 255}` with zero outward spatial expansion;
             pattern frames preserve exact per-frame pixel masks without temporal smearing).
  - `(4-a)`: Static (`> 40%`) vs. Dynamic (`> 25%`) spatial pattern distinction via Fourier phase
             drift + unified `>= 0.5s` continuity filter (`LABEL_STATIC_PATTERN`, `LABEL_DYNAMIC_PATTERN`).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np
import pandas as pd
import torch

from .config import (
    ALL_HAZARD_LABELS,
    FPSWindowSpec,
    IntervalRecord,
    LABEL_DYNAMIC_PATTERN,
    LABEL_INTERSECTION,
    LABEL_LUM_EXTENDED,
    LABEL_LUM_FLASH,
    LABEL_RED_EXTENDED,
    LABEL_RED_FLASH,
    LABEL_SAFE,
    LABEL_SCENE_TRANSITION,
    LABEL_STATIC_PATTERN,
    PSEConfig,
    PackedHazardBuffers,
    PartialMaskConfig,
    PartialVideoAnalysisResult,
    ViewingConfig,
    mask_to_spans,
)
from .mask_ops import (
    build_exact_weight_masks_u8,
    clean_speckles_packed,
    pack_bool_mask_2d,
    temporal_bridge_spans_packed,
    temporal_sliding_or_packed,
    timed_or_packed,
    unpack_bool_masks_3d,
)
from .metrics import (
    NomuraTemporalFilter,
    PixelDiagnosticTracker,
    compute_ppr_and_calibrated_series,
    compute_vfm_weibull_series,
)
from .photometry import PhotometricConverter, resolve_device
from .spatial import filter_static_pattern_runs
from .spatial_mask import PartialStaticPatternDetector
from .temporal import (
    build_flash_boolean_mask,
    build_iris_extended_mask,
    merge_ultrafast_transitions,
    trailing_1s_event_stats,
)
from .temporal_mask import (
    PartialTemporalTransitionEngine,
    RedPixelReversalTracker,
    build_committed_flash_core_packed,
    forward_window_or_packed,
    merge_ultrafast_transitions_with_masks,
)


def _resize_for_analysis(bgr: np.ndarray, max_width: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max_width <= 0 or w <= max_width:
        return bgr
    scale = max_width / float(w)
    new_w = max_width
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


PartialDetectorCache = dict[
    tuple[object, ...], tuple[PhotometricConverter, PartialStaticPatternDetector]
]


def _extract_masked_frame_stats(
    mask_bool: np.ndarray,
    lum_f16: np.ndarray,
    red_exc_f16: np.ndarray | None,
) -> tuple[float, float, float]:
    """Compute `(mask_max_lum, mask_max_sat_red_excess, mask_q76_sat_red_excess)` on `mask_bool`."""
    if not np.any(mask_bool):
        return 0.0, 0.0, 0.0

    lum_vals = lum_f16[mask_bool]
    max_lum = float(lum_vals.max())

    if red_exc_f16 is None:
        return max_lum, 0.0, 0.0

    red_vals = red_exc_f16[mask_bool]
    if red_vals.size == 0:
        return max_lum, 0.0, 0.0
    max_red = float(red_vals.max())
    if max_red <= 0.0:
        return max_lum, 0.0, 0.0
    q76_red = float(np.quantile(red_vals.astype(np.float32), 0.76))
    return max_lum, max_red, q76_red


def _extract_red_masked_stats(
    red_mask_bool: np.ndarray,
    sat_red_packed_2d: np.ndarray | None,
    red_exc_f16: np.ndarray | None,
    red_esc_f16: np.ndarray | None,
) -> tuple[float, float]:
    """Compute `(q95_sat_red_excess, q05_red_escape_beta)` over `red_mask_bool & is_sat_red`."""
    if (
        sat_red_packed_2d is None
        or red_exc_f16 is None
        or red_esc_f16 is None
        or not np.any(red_mask_bool)
    ):
        return 0.0, 1.0

    ana_w = red_mask_bool.shape[1]
    sat_red_bool = np.unpackbits(sat_red_packed_2d, axis=-1)[..., :ana_w].astype(bool)
    s_red = red_mask_bool & sat_red_bool
    if not np.any(s_red):
        return 0.0, 1.0

    exc_vals = red_exc_f16[s_red].astype(np.float32)
    esc_vals = red_esc_f16[s_red].astype(np.float32)
    if exc_vals.size == 0 or float(exc_vals.max()) <= 0.0:
        return 0.0, 1.0

    q95_exc = float(np.quantile(exc_vals, 0.95))
    q05_esc = float(np.quantile(esc_vals, 0.05))
    return q95_exc, q05_esc


def _split_static_dynamic_pattern_runs(
    raw_static: np.ndarray,
    raw_dynamic: np.ndarray,
    pat_areas: np.ndarray,
    pat_pairs: np.ndarray,
    min_run_frames: int,
    static_area_min: float,
    dynamic_area_min: float,
    min_pairs: int,
    fps: float,
    enable_dynamic: bool = True,
    bounds=None, min_duration=0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce unified `>= 0.5s` persistence on `raw_static | raw_dynamic`, bridging stepped motion.

    Bridges short duplicate-frame gaps (`<= 0.14s`, e.g. 7.5 Hz counterphase reversal or 12-15 fps
    stepped animation) strictly *between* two confirmed moving frames inside contiguous `> 25%`
    pattern spans (requiring `>= 2` motion frames so a single shot-cut never false-triggers).
    """
    n_frames = len(raw_static)
    if n_frames == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty

    eff_dynamic = raw_dynamic.copy()
    if enable_dynamic and np.any(raw_dynamic):
        cand_25 = (pat_pairs >= min_pairs) & (pat_areas > dynamic_area_min)
        max_step_gap = max(2, int(round(0.14 * max(fps, 1.0))))
        for s_c, e_c in mask_to_spans(cand_25):
            mov_pos = np.flatnonzero(raw_dynamic[s_c : e_c + 1]) + s_c
            if len(mov_pos) < 2:
                continue
            for m0, m1 in zip(mov_pos[:-1], mov_pos[1:]):
                close = m1 - m0 - 1 <= max_step_gap if bounds is None else bounds[m1] - bounds[m0 + 1] <= .14
                if close:
                    eff_dynamic[int(m0) : int(m1) + 1] = True

    raw_any = raw_static | eff_dynamic
    if bounds is None:
        b_any = filter_static_pattern_runs(raw_any, min_run_frames)
    else:
        b_any = raw_any.copy()
        for first, last in mask_to_spans(raw_any):
            if bounds[last + 1] - bounds[first] + 1e-9 < min_duration:
                b_any[first:last + 1] = False
    if not np.any(b_any):
        empty = np.zeros(n_frames, dtype=bool)
        return empty, empty

    is_dyn = eff_dynamic.copy()
    for s_idx, e_idx in mask_to_spans(b_any):
        seg_len = e_idx - s_idx + 1
        if seg_len >= 2:
            if is_dyn[s_idx] and (not is_dyn[s_idx + 1]) and (pat_areas[s_idx] > static_area_min):
                is_dyn[s_idx] = False
        if seg_len >= 3:
            seg_d = is_dyn[s_idx : e_idx + 1].copy()
            for k in range(1, seg_len - 1):
                if pat_areas[s_idx + k] > static_area_min:
                    votes = int(seg_d[k - 1]) + int(seg_d[k]) + int(seg_d[k + 1])
                    is_dyn[s_idx + k] = votes >= 2

    b_dp = b_any & is_dyn
    b_sp = b_any & (~is_dyn)
    return b_sp, b_dp


def _run_partial_analysis_stream(
    frame_iter: Iterable[tuple[int, float, np.ndarray]],
    fps: float,
    orig_width: int,
    orig_height: int,
    video_label: str,
    viewing: ViewingConfig,
    pse: PSEConfig,
    mask_cfg: PartialMaskConfig,
    device: torch.device,
    collect_physical_stats: bool,
    collect_masks: bool,
    detector_cache: PartialDetectorCache | None = None,
    hazard_types: Iterable[str] | None = None,
    frame_boundaries: Sequence[float] | None = None,
    on_frame: Callable[[int], None] | None = None,
) -> PartialVideoAnalysisResult:
    bounds = None if frame_boundaries is None else np.asarray(frame_boundaries) - frame_boundaries[0]
    selected = frozenset(ALL_HAZARD_LABELS if hazard_types is None else hazard_types)
    if not selected or not selected.issubset(ALL_HAZARD_LABELS):
        raise ValueError("지원하지 않는 위험 유형입니다.")
    # Flash and cut states are both needed to distinguish the intersection category.
    check_scene = not selected.isdisjoint((LABEL_LUM_FLASH, LABEL_SCENE_TRANSITION, LABEL_INTERSECTION))
    check_lum = check_scene or LABEL_LUM_EXTENDED in selected
    check_red = not selected.isdisjoint((LABEL_RED_FLASH, LABEL_RED_EXTENDED))
    check_pattern = not selected.isdisjoint((LABEL_STATIC_PATTERN, LABEL_DYNAMIC_PATTERN))
    if orig_width > viewing.analysis_max_width > 0:
        scale = viewing.analysis_max_width / float(orig_width)
        ana_w = viewing.analysis_max_width
        ana_h = max(2, int(round(orig_height * scale)))
    else:
        ana_w, ana_h = orig_width, orig_height

    geometry = viewing.resolve_geometry(ana_w, ana_h)
    fps_spec = FPSWindowSpec.from_fps(fps, pse)

    cache_key: tuple[object, ...] = (
        ana_w,
        ana_h,
        str(device),
        float(viewing.l_max_cd_m2),
        str(mask_cfg.pattern_detector_mode),
        str(mask_cfg.pattern_contrast_criterion),
        float(mask_cfg.ofcom_lum_max_min_cd_m2),
        float(mask_cfg.ofcom_michelson_min),
        float(mask_cfg.stft_peak_total_ratio_min),
        float(mask_cfg.stft_peak_band_ratio_min),
        float(mask_cfg.stft_subharmonic_prominence_min),
        bool(mask_cfg.stft_allow_radial_wedge_growth),
        float(mask_cfg.stft_prob_threshold),
        bool(mask_cfg.enable_dynamic_pattern),
        bool(mask_cfg.enhanced_spatial_pattern),
        float(mask_cfg.linear_offset_limit),
        int(mask_cfg.linear_num_offsets),
        float(mask_cfg.pattern_antialias_sigma_px),
        float(mask_cfg.pattern_full_period_cv_max),
        int(mask_cfg.pattern_min_parallel_lines),
        int(mask_cfg.sobel_top_k_per_dir),
        bool(mask_cfg.enable_gabor_fallback),
    )
    if detector_cache is not None and cache_key in detector_cache:
        converter, pattern_detector = detector_cache[cache_key]
        pattern_detector.reset()
        pattern_detector.set_fps(fps_spec.fps)
    else:
        converter = PhotometricConverter(l_max_cd_m2=viewing.l_max_cd_m2, pse=pse, device=device)
        pattern_detector = PartialStaticPatternDetector(
            geometry=geometry, pse=pse, device=device, mask_config=mask_cfg
        )
        pattern_detector.set_fps(fps_spec.fps)
        if detector_cache is not None:
            detector_cache[cache_key] = (converter, pattern_detector)

    temporal_engine = PartialTemporalTransitionEngine(fps_spec=fps_spec, pse=pse)
    diag_tracker = PixelDiagnosticTracker(
        height=ana_h, width=ana_w, w_1s=fps_spec.w_1s, pse=pse, device=device
    )
    red_rev_tracker = (
        RedPixelReversalTracker(
            height=ana_h, width=ana_w, w_1s=fps_spec.w_1s, pse=pse, device=device
        )
        if collect_masks and check_red
        else None
    )
    empty_packed = np.zeros((ana_h, (ana_w + 7) // 8), dtype=np.uint8)
    nomura_filter = NomuraTemporalFilter(fps=fps_spec.fps, device=device)

    timestamps_list: list[float] = []
    mean_y_rel_list: list[float] = []
    lum_step_area_list: list[float] = []
    red_step_area_list: list[float] = []
    raw_static_bool_list: list[bool] = []
    raw_dynamic_bool_list: list[bool] = []
    pat_area_list: list[float] = []
    pat_pairs_list: list[int] = []
    pat_cpd_list: list[float] = []
    pat_drift_hz_list: list[float] = []
    diag_25_list: list[int] = []
    nomura_raw_list: list[float] = []
    nomura_scaled_list: list[float] = []

    phys_mean_lum: list[float] = []
    phys_max_lum: list[float] = []
    phys_sat_red_frac: list[float] = []
    phys_q76_red_lin: list[float] = []
    phys_q76_sat_red_excess: list[float] = []
    phys_q24_red_escape_beta: list[float] = []

    frame_to_pos: dict[int, int] = {}
    lum_trail_p_list: list[np.ndarray] = []
    lum_trail_f_list: list[np.ndarray] = []
    red_trail_p_list: list[np.ndarray] = []
    red_trail_f_list: list[np.ndarray] = []
    raw_pat_packed_list: list[np.ndarray] = []
    raw_bright_packed_list: list[np.ndarray] = []
    raw_sat_red_packed_dict: dict[int, np.ndarray] = {}

    lum_f16_list: list[np.ndarray] = []
    red_exc_f16_dict: dict[int, np.ndarray] = {}
    red_esc_f16_dict: dict[int, np.ndarray] = {}

    need_pixel_stats_buf = collect_masks and collect_physical_stats
    min_rev_1s = max(2, int(mask_cfg.flash_min_reversals_1s))

    if bounds is not None:
        # Number of displayed samples inside each half-open one-second window.
        window_lengths = np.arange(len(bounds) - 1) + 1 - np.searchsorted(
            bounds[:-1], bounds[:-1] - pse.window_1s_ms / 1000, side="right"
        )
    with torch.no_grad():
        for frame_idx, t_ms, raw_bgr in frame_iter:
            pos_idx = len(timestamps_list)
            frame_to_pos[frame_idx] = pos_idx

            elapsed = None
            if bounds is not None:
                diag_tracker.w_1s = int(window_lengths[pos_idx])
                if red_rev_tracker is not None:
                    red_rev_tracker.w_1s = diag_tracker.w_1s
                if pos_idx:
                    elapsed = bounds[pos_idx] - bounds[pos_idx - 1]
                    if check_pattern:
                        pattern_detector.set_fps(1 / elapsed)

            bgr = _resize_for_analysis(raw_bgr, viewing.analysis_max_width)
            rgb_lin, lum, u_prime, v_prime, is_sat_red = converter.convert_bgr(bgr)

            lum_area = red_area = 0.0
            if check_lum or check_red:
                lum_area, red_area = temporal_engine.update(
                    frame_idx=frame_idx, t_ms=t_ms, lum=lum, u_prime=u_prime, v_prime=v_prime,
                    is_sat_red=is_sat_red, check_lum=check_lum, check_scene=check_scene, check_red=check_red,
                )
            diag_cnt = diag_tracker.update(lum) if check_lum else 0

            if check_pattern:
                is_st_pat, is_dy_pat, pat_area, pat_pairs, pat_cpd, pat_drift_hz, pat_mask = (
                    pattern_detector.inspect_frame_with_motion(lum, close_scale=mask_cfg.pattern_close_scale)
                )
            else:
                is_st_pat, is_dy_pat, pat_area, pat_pairs, pat_cpd, pat_drift_hz, pat_mask = (
                    False, False, 0.0, 0, 0.0, 0.0, None
                )
            if collect_masks:
                if check_lum:
                    lum_rc = diag_tracker._running_counts
                    lum_trail_p_list.append(pack_bool_mask_2d(lum_rc >= min_rev_1s))
                    lum_trail_f_list.append(pack_bool_mask_2d(lum_rc >= 2))
                else:
                    lum_trail_p_list.append(empty_packed)
                    lum_trail_f_list.append(empty_packed)
                if red_rev_tracker is not None:
                    red_rc = red_rev_tracker.update(u_prime, v_prime, is_sat_red)
                    red_trail_p_list.append(pack_bool_mask_2d(red_rc >= min_rev_1s))
                    red_trail_f_list.append(pack_bool_mask_2d(red_rc >= 2))
                else:
                    red_trail_p_list.append(empty_packed)
                    red_trail_f_list.append(empty_packed)

                raw_pat_packed_list.append(pack_bool_mask_2d(pat_mask) if pat_mask is not None else empty_packed)
                raw_bright_packed_list.append(pack_bool_mask_2d(lum >= pse.delta_lum_min_cd_m2))
                if check_red and bool(is_sat_red.any().item()):
                    raw_sat_red_packed_dict[pos_idx] = pack_bool_mask_2d(is_sat_red)

            nom_raw, nom_scaled = nomura_filter.update(rgb_lin, elapsed)
            mean_y_rel = float((lum.mean() / max(viewing.l_max_cd_m2, 1e-6)).item())

            timestamps_list.append(t_ms)
            if on_frame is not None:
                on_frame(len(timestamps_list))
            mean_y_rel_list.append(mean_y_rel)
            lum_step_area_list.append(lum_area)
            red_step_area_list.append(red_area)
            raw_static_bool_list.append(is_st_pat)
            raw_dynamic_bool_list.append(is_dy_pat)
            pat_area_list.append(pat_area)
            pat_pairs_list.append(pat_pairs)
            pat_cpd_list.append(pat_cpd)
            pat_drift_hz_list.append(pat_drift_hz)
            diag_25_list.append(diag_cnt)
            nomura_raw_list.append(nom_raw)
            nomura_scaled_list.append(nom_scaled)

            if collect_physical_stats:
                r_lin = rgb_lin[..., 0]
                g_lin = rgb_lin[..., 1]
                b_lin = rgb_lin[..., 2]
                gb_lin = g_lin + b_lin
                rgb_sum = torch.clamp(r_lin + gb_lin, min=1e-6)
                sat_ratio_ok = (r_lin / rgb_sum) >= pse.sat_red_ratio_min
                sat_red_excess = torch.where(
                    sat_ratio_ok,
                    torch.clamp(r_lin - gb_lin, min=0.0),
                    torch.zeros_like(r_lin),
                )
                red_escape_beta = torch.where(
                    is_sat_red,
                    torch.clamp((0.72 / 0.28) * gb_lin / torch.clamp(r_lin, min=1e-6), 0.0, 1.0),
                    torch.ones_like(r_lin),
                )
                p_stats = torch.stack(
                    [
                        lum.mean(),
                        lum.max(),
                        is_sat_red.float().mean(),
                        torch.quantile(r_lin.reshape(-1), 0.76),
                        torch.quantile(sat_red_excess.reshape(-1), 0.76),
                        torch.quantile(red_escape_beta.reshape(-1), 0.24),
                    ]
                ).tolist()
                phys_mean_lum.append(float(p_stats[0]))
                phys_max_lum.append(float(p_stats[1]))
                phys_sat_red_frac.append(float(p_stats[2]))
                phys_q76_red_lin.append(float(p_stats[3]))
                phys_q76_sat_red_excess.append(float(p_stats[4]))
                phys_q24_red_escape_beta.append(float(p_stats[5]))

                if need_pixel_stats_buf:
                    lum_f16_list.append(lum.to(torch.float16).cpu().numpy())
                    if bool(sat_ratio_ok.any().item()):
                        red_exc_f16_dict[pos_idx] = sat_red_excess.to(torch.float16).cpu().numpy()
                    if bool(is_sat_red.any().item()):
                        red_esc_f16_dict[pos_idx] = red_escape_beta.to(torch.float16).cpu().numpy()

    total_frames = len(timestamps_list)
    timestamps_ms = np.asarray(timestamps_list, dtype=np.float64)
    mean_y_rel_arr = np.asarray(mean_y_rel_list, dtype=np.float32)
    raw_static_mask = np.asarray(raw_static_bool_list, dtype=bool)
    raw_dynamic_mask = np.asarray(raw_dynamic_bool_list, dtype=bool)
    raw_pat_mask = raw_static_mask | raw_dynamic_mask
    pat_areas_arr = np.asarray(pat_area_list, dtype=np.float32)
    pat_pairs_arr = np.asarray(pat_pairs_list, dtype=np.int32)
    pat_cpds_arr = np.asarray(pat_cpd_list, dtype=np.float32)
    pat_drift_arr = np.asarray(pat_drift_hz_list, dtype=np.float32)
    diag_25_arr = np.asarray(diag_25_list, dtype=np.int32)
    nomura_raw_arr = np.asarray(nomura_raw_list, dtype=np.float32)
    nomura_scaled_arr = np.asarray(nomura_scaled_list, dtype=np.float32)

    if collect_masks:
        lum_events, lum_ev_masks = merge_ultrafast_transitions_with_masks(
            temporal_engine.lum_flash_state.events,
            temporal_engine.lum_flash_state.event_packed_masks,
            pse.ultrafast_merge_ms,
        )
        scene_events, scene_ev_masks = merge_ultrafast_transitions_with_masks(
            temporal_engine.scene_cut_state.events,
            temporal_engine.scene_cut_state.event_packed_masks,
            pse.ultrafast_merge_ms,
        )
        red_events, red_ev_masks = merge_ultrafast_transitions_with_masks(
            temporal_engine.red_flash_state.events,
            temporal_engine.red_flash_state.event_packed_masks,
            pse.ultrafast_merge_ms,
        )
    else:
        lum_events = merge_ultrafast_transitions(
            temporal_engine.lum_flash_state.events, pse.ultrafast_merge_ms
        )
        scene_events = merge_ultrafast_transitions(
            temporal_engine.scene_cut_state.events, pse.ultrafast_merge_ms
        )
        red_events = merge_ultrafast_transitions(
            temporal_engine.red_flash_state.events, pse.ultrafast_merge_ms
        )
        lum_ev_masks = []
        scene_ev_masks = []
        red_ev_masks = []

    b_lf = build_flash_boolean_mask(
        total_frames=total_frames,
        timestamps_ms=timestamps_ms,
        events=lum_events,
        min_transitions=pse.flash_min_transitions,
        spacing_stride=2,
        safe_gap_ms=fps_spec.safe_gap_ms,
        window_1s_ms=pse.window_1s_ms,
    )
    b_st = build_flash_boolean_mask(
        total_frames=total_frames,
        timestamps_ms=timestamps_ms,
        events=scene_events,
        min_transitions=pse.scene_min_transitions,
        spacing_stride=1,
        safe_gap_ms=fps_spec.safe_gap_ms,
        window_1s_ms=pse.window_1s_ms,
    )
    b_rf = build_flash_boolean_mask(
        total_frames=total_frames,
        timestamps_ms=timestamps_ms,
        events=red_events,
        min_transitions=pse.flash_min_transitions,
        spacing_stride=2,
        safe_gap_ms=fps_spec.safe_gap_ms,
        window_1s_ms=pse.window_1s_ms,
    )

    lum_c1s, lum_a1s, lum_m1s = trailing_1s_event_stats(timestamps_ms, lum_events, pse.window_1s_ms)
    scn_c1s, scn_a1s, scn_m1s = trailing_1s_event_stats(
        timestamps_ms, scene_events, pse.window_1s_ms
    )
    red_c1s, red_a1s, red_m1s = trailing_1s_event_stats(timestamps_ms, red_events, pse.window_1s_ms)

    b_le_raw = build_iris_extended_mask(
        total_frames=total_frames,
        timestamps_ms=timestamps_ms,
        events=lum_events,
        counts_1s=lum_c1s,
        fps_spec=fps_spec,
        pse=pse,
        boundaries=bounds,
    ) if LABEL_LUM_EXTENDED in selected else np.zeros(total_frames, dtype=bool)
    b_re_raw = build_iris_extended_mask(
        total_frames=total_frames,
        timestamps_ms=timestamps_ms,
        events=red_events,
        counts_1s=red_c1s,
        fps_spec=fps_spec,
        pse=pse,
        boundaries=bounds,
    ) if LABEL_RED_EXTENDED in selected else np.zeros(total_frames, dtype=bool)

    # `(4-a)`: Unified >= 0.5s continuity on static(>40%) | dynamic(>25%), cleanly split into 2 labels
    b_sp, b_dp = _split_static_dynamic_pattern_runs(
        raw_static=raw_static_mask,
        raw_dynamic=raw_dynamic_mask,
        pat_areas=pat_areas_arr,
        pat_pairs=pat_pairs_arr,
        min_run_frames=fps_spec.n_static_0p5s,
        static_area_min=pse.pattern_area_min,
        dynamic_area_min=pse.dynamic_pattern_area_min,
        min_pairs=pse.pattern_min_pairs,
        fps=fps_spec.fps,
        enable_dynamic=mask_cfg.enable_dynamic_pattern,
        bounds=bounds, min_duration=pse.pattern_min_duration_sec,
    )

    final_masks: dict[str, np.ndarray] = {
        LABEL_LUM_FLASH: b_lf & (~b_st),
        LABEL_INTERSECTION: b_lf & b_st,
        LABEL_SCENE_TRANSITION: b_st & (~b_lf),
        LABEL_RED_FLASH: b_rf,
        LABEL_LUM_EXTENDED: b_le_raw & (~b_lf),
        LABEL_RED_EXTENDED: b_re_raw & (~b_rf),
        LABEL_STATIC_PATTERN: b_sp,
        LABEL_DYNAMIC_PATTERN: b_dp,
    }

    for label in ALL_HAZARD_LABELS:
        if label not in selected:
            final_masks[label] = np.zeros(total_frames, dtype=bool)

    any_danger = np.zeros(total_frames, dtype=bool)
    for m in final_masks.values():
        any_danger |= m

    risk_ppr_arr, risk_cal_arr = compute_ppr_and_calibrated_series(
        total_frames=total_frames,
        geometry=geometry,
        pse=pse,
        fps_spec=fps_spec,
        lum_counts_1s=lum_c1s,
        lum_areas_1s=lum_a1s,
        lum_mags_1s=lum_m1s,
        scene_counts_1s=scn_c1s,
        scene_areas_1s=scn_a1s,
        scene_mags_1s=scn_m1s,
        red_counts_1s=red_c1s,
        red_areas_1s=red_a1s,
        red_mags_1s=red_m1s,
        pat_areas=pat_areas_arr,
        pat_pairs=pat_pairs_arr,
        pat_cpds=pat_cpds_arr,
        any_danger_mask=any_danger,
        b_le=final_masks[LABEL_LUM_EXTENDED],
        b_re=final_masks[LABEL_RED_EXTENDED],
        b_sp=b_sp,
        b_dp=b_dp,
        pat_is_dynamic=(raw_dynamic_mask | b_dp),
    )
    risk_vfm_arr = compute_vfm_weibull_series(
        mean_y_rel=mean_y_rel_arr,
        fps=fps_spec.fps,
        geometry=geometry,
        l_max_cd_m2=viewing.l_max_cd_m2,
    )

    intervals_by_label: dict[str, list[tuple[int, int]]] = {}
    interval_records: list[IntervalRecord] = []
    dt_sec = 1.0 / fps_spec.fps

    for label in ALL_HAZARD_LABELS:
        spans = mask_to_spans(final_masks[label])
        intervals_by_label[label] = spans
        for s_idx, e_idx in spans:
            s_sec = float(timestamps_ms[s_idx] / 1000.0)
            e_sec = float(bounds[e_idx + 1] if bounds is not None else timestamps_ms[e_idx] / 1000.0 + dt_sec)
            sl = slice(s_idx, e_idx + 1)
            interval_records.append(
                IntervalRecord(
                    label=label,
                    start_frame=s_idx,
                    end_frame=e_idx,
                    start_sec=round(s_sec, 4),
                    end_sec=round(e_sec, 4),
                    duration_sec=round(e_sec - s_sec, 4),
                    peak_risk_calibrated=round(float(np.max(risk_cal_arr[sl])), 2),
                    peak_risk_ppr_pct=round(float(np.max(risk_ppr_arr[sl])), 2),
                    peak_risk_nomura=round(float(np.max(nomura_raw_arr[sl])), 4),
                    peak_risk_vfm_weibull=round(float(np.max(risk_vfm_arr[sl])), 2),
                )
            )

    interval_records.sort(key=lambda rec: (rec.start_frame, rec.end_frame, rec.label))
    active_labels = [lbl for lbl in ALL_HAZARD_LABELS if intervals_by_label[lbl]]
    is_dangerous = bool(active_labels)

    frame_label_strs: list[str] = []
    for idx in range(total_frames):
        lbls = [lbl for lbl in ALL_HAZARD_LABELS if final_masks[lbl][idx]]
        frame_label_strs.append("+".join(lbls) if lbls else LABEL_SAFE)

    frame_metrics_df = pd.DataFrame(
        {
            "frame": np.arange(total_frames, dtype=np.int32),
            "timestamp_ms": np.round(timestamps_ms, 3),
            "hazard_labels": frame_label_strs,
            "is_dangerous": any_danger,
            "lum_step_area": np.round(lum_step_area_list, 4),
            "red_step_area": np.round(red_step_area_list, 4),
            "lum_transitions_1s": lum_c1s,
            "scene_transitions_1s": scn_c1s,
            "red_transitions_1s": red_c1s,
            "pattern_area": np.round(pat_areas_arr, 4),
            "pattern_pairs": pat_pairs_arr,
            "pattern_cpd": np.round(pat_cpds_arr, 3),
            "pattern_is_dynamic": (raw_dynamic_mask | b_dp),
            "pattern_drift_hz": np.round(pat_drift_arr, 3),
            "diag_transitions_25pct": diag_25_arr,
            "risk_ppr_pct": np.round(risk_ppr_arr, 3),
            "risk_calibrated": np.round(risk_cal_arr, 3),
            "risk_nomura": np.round(nomura_raw_arr, 5),
            "risk_nomura_scaled": np.round(nomura_scaled_arr, 3),
            "risk_vfm_weibull": np.round(risk_vfm_arr, 3),
        }
    )

    file_stem = Path(video_label).name
    if interval_records:
        intervals_df = pd.DataFrame(
            [
                {
                    "파일명": file_stem,
                    "위험 구분": rec.label,
                    "시작 프레임": rec.start_frame,
                    "끝 프레임": rec.end_frame,
                    "시작 시각(s)": rec.start_sec,
                    "끝 시각(s)": rec.end_sec,
                    "지속 시간(s)": rec.duration_sec,
                    "최대 risk_calibrated": rec.peak_risk_calibrated,
                    "최대 risk_ppr_pct": rec.peak_risk_ppr_pct,
                    "최대 risk_nomura": rec.peak_risk_nomura,
                    "최대 risk_vfm_weibull": rec.peak_risk_vfm_weibull,
                }
                for rec in interval_records
            ]
        )
    else:
        intervals_df = pd.DataFrame(
            [
                {
                    "파일명": file_stem,
                    "위험 구분": LABEL_SAFE,
                    "시작 프레임": -1,
                    "끝 프레임": -1,
                    "시작 시각(s)": 0.0,
                    "끝 시각(s)": 0.0,
                    "지속 시간(s)": 0.0,
                    "최대 risk_calibrated": round(
                        float(np.max(risk_cal_arr)) if total_frames else 0.0, 2
                    ),
                    "최대 risk_ppr_pct": round(
                        float(np.max(risk_ppr_arr)) if total_frames else 0.0, 2
                    ),
                    "최대 risk_nomura": round(
                        float(np.max(nomura_raw_arr)) if total_frames else 0.0, 4
                    ),
                    "최대 risk_vfm_weibull": round(
                        float(np.max(risk_vfm_arr)) if total_frames else 0.0, 2
                    ),
                }
            ]
        )

    all_masks = dict(final_masks)
    all_masks.update(
        {
            "raw_lum_flash": b_lf,
            "raw_scene_transition": b_st,
            "raw_lum_extended": b_le_raw,
            "raw_red_extended": b_re_raw,
            "raw_static_pattern": raw_static_mask,
            "raw_dynamic_pattern": raw_dynamic_mask,
        }
    )

    # -----------------------------------------------------------------------
    # Exact-Pixel Partial Hazard Mask Assembly (`base` only, zero outward expansion)
    # -----------------------------------------------------------------------
    weight_masks_u8: np.ndarray | None = None
    active_mask_area: np.ndarray | None = None
    packed_hazards: PackedHazardBuffers | None = None

    mask_max_lum_arr = np.zeros(total_frames, dtype=np.float32)
    mask_max_red_arr = np.zeros(total_frames, dtype=np.float32)
    mask_q76_red_arr = np.zeros(total_frames, dtype=np.float32)
    red_mask_exc_arr = np.zeros(total_frames, dtype=np.float32)
    red_mask_esc_arr = np.ones(total_frames, dtype=np.float32)

    if collect_masks:
        packed_w = (ana_w + 7) // 8
        if total_frames > 0:
            lum_trail_p = np.stack(lum_trail_p_list, axis=0)
            lum_trail_f = np.stack(lum_trail_f_list, axis=0)
            red_trail_p = np.stack(red_trail_p_list, axis=0)
            red_trail_f = np.stack(red_trail_f_list, axis=0)
            raw_pat_packed = np.stack(raw_pat_packed_list, axis=0)
            raw_bright_packed = np.stack(raw_bright_packed_list, axis=0)
        else:
            empty_p = np.zeros((0, ana_h, packed_w), dtype=np.uint8)
            lum_trail_p = empty_p
            lum_trail_f = empty_p
            red_trail_p = empty_p
            red_trail_f = empty_p
            raw_pat_packed = empty_p
            raw_bright_packed = empty_p

        del (
            lum_trail_p_list,
            lum_trail_f_list,
            red_trail_p_list,
            red_trail_f_list,
            raw_pat_packed_list,
            raw_bright_packed_list,
        )

        fwd_win = fps_spec.w_1s + fps_spec.k_trans
        def forward_union(masks):
            if bounds is None:
                return forward_window_or_packed(masks, fwd_win)
            return timed_or_packed(masks, bounds[:-1], 0, (pse.window_1s_ms + pse.max_transition_ms) / 1000)

        lum_osc_p = forward_union(lum_trail_p)
        lum_osc_f = forward_union(lum_trail_f)
        red_osc_p = forward_union(red_trail_p)
        red_osc_f = forward_union(red_trail_f)
        del lum_trail_p, lum_trail_f, red_trail_p, red_trail_f

        lum_ev_core = build_committed_flash_core_packed(
            total_frames=total_frames,
            ana_height=ana_h,
            ana_width=ana_w,
            events=lum_events,
            event_masks=lum_ev_masks,
            frame_to_pos=frame_to_pos,
            osc_primary_packed=lum_osc_p,
            osc_fallback_packed=lum_osc_f,
            residual_area_cap=mask_cfg.flash_residual_area_cap,
        )
        red_ev_core = build_committed_flash_core_packed(
            total_frames=total_frames,
            ana_height=ana_h,
            ana_width=ana_w,
            events=red_events,
            event_masks=red_ev_masks,
            frame_to_pos=frame_to_pos,
            osc_primary_packed=red_osc_p,
            osc_fallback_packed=red_osc_f,
            residual_area_cap=mask_cfg.flash_residual_area_cap,
        )
        del lum_osc_p, red_osc_p

        r_win = max(2, int(round(mask_cfg.temporal_window_sec * fps_spec.fps)))
        safe_gap_frames = max(r_win * 2, int(math.ceil((fps_spec.safe_gap_ms / 1000.0) * fps_spec.fps)))
        ext_bridge_frames = max(safe_gap_frames, int(round(mask_cfg.extended_bridge_sec * fps_spec.fps)))

        in_lum_flash_only = final_masks[LABEL_LUM_FLASH]
        in_lum_ext_only = final_masks[LABEL_LUM_EXTENDED]
        in_lum_partial = in_lum_flash_only | in_lum_ext_only
        in_red_flash_only = final_masks[LABEL_RED_FLASH]
        in_red_ext_only = final_masks[LABEL_RED_EXTENDED]
        in_red_temp = in_red_flash_only | in_red_ext_only
        in_pat_cat = final_masks[LABEL_STATIC_PATTERN] | final_masks[LABEL_DYNAMIC_PATTERN]
        in_scene = final_masks[LABEL_SCENE_TRANSITION] | final_masks[LABEL_INTERSECTION]

        # 1) Luminance flash & extended flash core mask
        def pool(core):
            if bounds is None:
                return temporal_sliding_or_packed(core, r_win)
            return timed_or_packed(core, bounds[:-1], mask_cfg.temporal_window_sec, mask_cfg.temporal_window_sec)

        gap_options = {}
        ext_options = {}
        if bounds is not None:
            gap = max(mask_cfg.temporal_window_sec * 2, fps_spec.safe_gap_ms / 1000)
            gap_options = dict(times=bounds[:-1], gap_seconds=gap)
            ext_options = dict(times=bounds[:-1], gap_seconds=max(gap, mask_cfg.extended_bridge_sec))
        pooled_lum = pool(lum_ev_core)
        bridged_lum = temporal_bridge_spans_packed(
            pooled_lum, mask_to_spans(in_lum_flash_only), safe_gap_frames, **gap_options
        )
        if np.any(in_lum_ext_only):
            bridged_lum = temporal_bridge_spans_packed(
                bridged_lum, mask_to_spans(in_lum_ext_only), ext_bridge_frames, **ext_options
            )

        # 2) Saturated-red flash & extended flash core mask
        pooled_red = pool(red_ev_core)
        bridged_red = temporal_bridge_spans_packed(
            pooled_red, mask_to_spans(in_red_flash_only), safe_gap_frames, **gap_options
        )
        if np.any(in_red_ext_only):
            bridged_red = temporal_bridge_spans_packed(
                bridged_red, mask_to_spans(in_red_ext_only), ext_bridge_frames, **ext_options
            )
        for idx in np.flatnonzero(in_red_temp):
            if not np.any(bridged_red[idx]) and idx in raw_sat_red_packed_dict:
                bridged_red[idx] = raw_sat_red_packed_dict[idx]

        # 3) Exact per-frame static & dynamic spatial pattern core mask (`(3-a)`: no temporal smearing!)
        pat_exact = np.zeros_like(raw_pat_packed)
        if np.any(in_pat_cat):
            pat_exact[in_pat_cat] = raw_pat_packed[in_pat_cat]
            # Only fill strictly all-zero dropouts inside confirmed pattern spans (`max_gap_frames=0`)
            pat_exact = temporal_bridge_spans_packed(
                pat_exact, mask_to_spans(in_pat_cat), max_gap_frames=0
            )

        # 4) Combine exact hazard masks & clean isolated speckles
        full_ones_2d = pack_bool_mask_2d(np.ones((ana_h, ana_w), dtype=bool))
        confirmed_core_packed = np.zeros_like(raw_pat_packed)
        if np.any(in_lum_partial):
            confirmed_core_packed[in_lum_partial] |= bridged_lum[in_lum_partial]
        if np.any(in_red_temp):
            confirmed_core_packed[in_red_temp] |= bridged_red[in_red_temp]
        if np.any(in_pat_cat):
            confirmed_core_packed[in_pat_cat] |= pat_exact[in_pat_cat]

        if np.any(in_scene):
            if mask_cfg.fullscreen_scene_transition:
                confirmed_core_packed[in_scene] = full_ones_2d[None, :, :]
            else:
                scn_core = build_committed_flash_core_packed(
                    total_frames=total_frames,
                    ana_height=ana_h,
                    ana_width=ana_w,
                    events=scene_events,
                    event_masks=scene_ev_masks,
                    frame_to_pos=frame_to_pos,
                    osc_primary_packed=lum_osc_f,
                    osc_fallback_packed=lum_osc_f,
                    residual_area_cap=0.70,
                )
                scn_bridged = temporal_bridge_spans_packed(
                    temporal_sliding_or_packed(scn_core, r_win),
                    mask_to_spans(in_scene),
                    safe_gap_frames,
                )
                confirmed_core_packed[in_scene] |= scn_bridged[in_scene]

        partial_danger_only = any_danger & (
            ~(in_scene if mask_cfg.fullscreen_scene_transition else np.zeros_like(in_scene))
        )
        confirmed_core_packed = clean_speckles_packed(
            confirmed_core_packed,
            active_frame_mask=partial_danger_only,
            width=ana_w,
            min_cc_area_px=mask_cfg.min_cc_area_px,
        )

        for idx in np.flatnonzero(any_danger):
            if not np.any(confirmed_core_packed[idx]):
                confirmed_core_packed[idx] = raw_bright_packed[idx]

        # 5) Dedicated red-channel exact core mask (`W_{R,t}` for B2)
        red_confirmed_core_packed = np.zeros_like(confirmed_core_packed)
        if np.any(in_red_temp):
            red_confirmed_core_packed[in_red_temp] = bridged_red[in_red_temp]
            red_confirmed_core_packed = clean_speckles_packed(
                red_confirmed_core_packed,
                active_frame_mask=in_red_temp,
                width=ana_w,
                min_cc_area_px=mask_cfg.min_cc_area_px,
            )

        del lum_ev_core, red_ev_core, lum_osc_f, red_osc_f, raw_pat_packed, raw_bright_packed

        # 6) Exact per-frame masked physical statistics
        if need_pixel_stats_buf and total_frames > 0:
            for idx in range(total_frames):
                has_conf = bool(any_danger[idx]) and bool(np.any(confirmed_core_packed[idx]))
                has_r_conf = bool(in_red_temp[idx]) and bool(np.any(red_confirmed_core_packed[idx]))
                if not (has_conf or has_r_conf):
                    continue

                lum_arr = lum_f16_list[idx]
                red_arr = red_exc_f16_dict.get(idx)
                esc_arr = red_esc_f16_dict.get(idx)
                sat_p2d = raw_sat_red_packed_dict.get(idx)

                if has_conf:
                    m_conf = unpack_bool_masks_3d(confirmed_core_packed[idx : idx + 1], ana_w)[0]
                    ml, mr, mq = _extract_masked_frame_stats(m_conf, lum_arr, red_arr)
                    mask_max_lum_arr[idx] = ml
                    mask_max_red_arr[idx] = mr
                    mask_q76_red_arr[idx] = mq

                if has_r_conf:
                    mr_conf = unpack_bool_masks_3d(red_confirmed_core_packed[idx : idx + 1], ana_w)[0]
                    rexc, resc = _extract_red_masked_stats(mr_conf, sat_p2d, red_arr, esc_arr)
                    red_mask_exc_arr[idx] = rexc
                    red_mask_esc_arr[idx] = resc

        raw_sat_red_packed_dict.clear()
        lum_f16_list.clear()
        red_exc_f16_dict.clear()
        red_esc_f16_dict.clear()

        weight_masks_u8, active_mask_area = build_exact_weight_masks_u8(
            packed_core=confirmed_core_packed,
            active_frame_mask=any_danger,
            geometry=geometry,
            fps=fps_spec.fps,
            mask_cfg=mask_cfg,
            hold_run_tails=False, times=None if bounds is None else bounds[:-1],
        )
        packed_hazards = PackedHazardBuffers(
            analysis_height=ana_h,
            analysis_width=ana_w,
            confirmed_core_packed=confirmed_core_packed,
            red_confirmed_core_packed=red_confirmed_core_packed,
        )

    physical_stats: dict[str, np.ndarray] | None = None
    if collect_physical_stats:
        area_stat = (
            active_mask_area
            if active_mask_area is not None
            else np.zeros(total_frames, dtype=np.float32)
        )
        physical_stats = {
            "mean_lum_cd_m2": np.asarray(phys_mean_lum, dtype=np.float32),
            "max_lum_cd_m2": np.asarray(phys_max_lum, dtype=np.float32),
            "sat_red_area": np.asarray(phys_sat_red_frac, dtype=np.float32),
            "q76_red_lin": np.asarray(phys_q76_red_lin, dtype=np.float32),
            "q76_sat_red_excess": np.asarray(phys_q76_sat_red_excess, dtype=np.float32),
            "q24_red_escape_beta": np.asarray(phys_q24_red_escape_beta, dtype=np.float32),
            "mask_max_lum_cd_m2": mask_max_lum_arr,
            "mask_max_sat_red_excess": mask_max_red_arr,
            "mask_q76_sat_red_excess": mask_q76_red_arr,
            "red_mask_sat_red_excess": red_mask_exc_arr,
            "red_mask_red_escape_beta": red_mask_esc_arr,
            "active_mask_area": area_stat,
        }

    return PartialVideoAnalysisResult(
        video_path=str(video_label),
        fps=fps_spec.fps,
        total_frames=total_frames,
        orig_width=orig_width,
        orig_height=orig_height,
        analysis_width=ana_w,
        analysis_height=ana_h,
        device=str(device),
        geometry=geometry,
        fps_spec=fps_spec,
        is_dangerous=is_dangerous,
        active_labels=active_labels,
        intervals=interval_records,
        intervals_by_label=intervals_by_label,
        frame_masks=all_masks,
        frame_metrics_df=frame_metrics_df,
        intervals_df=intervals_df,
        physical_stats=physical_stats,
        mask_config=mask_cfg,
        l_max_cd_m2=float(viewing.l_max_cd_m2),
        weight_masks_u8=weight_masks_u8,
        active_mask_area=active_mask_area,
        packed_hazards=packed_hazards,
    )


def analyze_frame_stream(
    frame_iter: Iterable[tuple[int, float, np.ndarray]],
    fps: float,
    orig_width: int,
    orig_height: int,
    *,
    video_name: str = "<stream>",
    viewing: ViewingConfig | None = None,
    pse: PSEConfig | None = None,
    mask_config: PartialMaskConfig | None = None,
    device: str | torch.device | None = None,
    collect_physical_stats: bool = True,
    collect_masks: bool = False,
    detector_cache: PartialDetectorCache | None = None,
) -> PartialVideoAnalysisResult:
    """Analyze a streaming iterable of `(frame_idx, timestamp_ms, bgr_u8)` tuples."""
    view_cfg = viewing or ViewingConfig()
    pse_cfg = pse or PSEConfig()
    m_cfg = mask_config or PartialMaskConfig()
    dev = resolve_device(device)
    clean_fps = float(fps) if (fps > 0.0 and math.isfinite(fps)) else 30.0
    return _run_partial_analysis_stream(
        frame_iter=frame_iter,
        fps=clean_fps,
        orig_width=orig_width,
        orig_height=orig_height,
        video_label=video_name,
        viewing=view_cfg,
        pse=pse_cfg,
        mask_cfg=m_cfg,
        device=dev,
        collect_physical_stats=collect_physical_stats,
        collect_masks=collect_masks,
        detector_cache=detector_cache,
    )


def analyze_frames(
    frames_bgr: Sequence[np.ndarray],
    fps: float,
    *,
    timestamps_ms: Sequence[float] | None = None,
    video_name: str = "<memory>",
    viewing: ViewingConfig | None = None,
    pse: PSEConfig | None = None,
    mask_config: PartialMaskConfig | None = None,
    device: str | torch.device | None = None,
    collect_physical_stats: bool = True,
    collect_masks: bool = True,
) -> PartialVideoAnalysisResult:
    """Analyze an in-memory sequence of BGR `uint8` frames with exact-pixel hazard localization."""
    if not frames_bgr:
        raise ValueError("`frames_bgr` must contain at least one frame.")
    view_cfg = viewing or ViewingConfig()
    pse_cfg = pse or PSEConfig()
    m_cfg = mask_config or PartialMaskConfig()
    dev = resolve_device(device)

    h, w = frames_bgr[0].shape[:2]
    clean_fps = float(fps) if (fps > 0.0 and math.isfinite(fps)) else 30.0
    dt_ms = 1000.0 / clean_fps

    def _gen() -> Iterable[tuple[int, float, np.ndarray]]:
        for idx, frame in enumerate(frames_bgr):
            t_ms = float(timestamps_ms[idx]) if timestamps_ms is not None else (idx * dt_ms)
            yield idx, t_ms, frame

    return _run_partial_analysis_stream(
        frame_iter=_gen(),
        fps=clean_fps,
        orig_width=w,
        orig_height=h,
        video_label=video_name,
        viewing=view_cfg,
        pse=pse_cfg,
        mask_cfg=m_cfg,
        device=dev,
        collect_physical_stats=collect_physical_stats,
        collect_masks=collect_masks,
    )


def analyze_video(
    video_path: str | Path,
    *,
    viewing: ViewingConfig | None = None,
    pse: PSEConfig | None = None,
    mask_config: PartialMaskConfig | None = None,
    device: str | torch.device | None = None,
    use_container_timestamps: bool = False,
    frame_boundaries: Sequence[float] | None = None,
    collect_physical_stats: bool = True,
    collect_masks: bool = True,
    detector_cache: PartialDetectorCache | None = None,
    hazard_types: Iterable[str] | None = None,
    on_frame: Callable[[int], None] | None = None,
) -> PartialVideoAnalysisResult:
    """Analyze a video file on disk, returning 8-category PSE intervals, exact-pixel masks, and stats."""
    path_obj = Path(video_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Video file not found: {path_obj}")

    cap = cv2.VideoCapture(str(path_obj))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {path_obj}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_boundaries is not None:
            fps = (len(frame_boundaries) - 1) / (frame_boundaries[-1] - frame_boundaries[0])
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        first_ok, first_frame = cap.read()
        if not first_ok or first_frame is None:
            raise RuntimeError(f"Video contains no readable frames: {path_obj}")
        if orig_w <= 0 or orig_h <= 0:
            orig_h, orig_w = first_frame.shape[:2]

        view_cfg = viewing or ViewingConfig()
        pse_cfg = pse or PSEConfig()
        m_cfg = mask_config or PartialMaskConfig()
        dev = resolve_device(device)
        dt_ms = 1000.0 / fps

        def _video_gen() -> Iterable[tuple[int, float, np.ndarray]]:
            # Exactly one outstanding read: overlap CPU decode with analysis
            # without seeking, dropping frames or buffering the entire video.
            pending = decoder.submit(cap.read)
            yield 0, 0.0, first_frame
            idx = 1
            prev_t = 0.0
            while True:
                ok, frame = pending.result()
                if not ok or frame is None:
                    break
                if frame_boundaries is not None:
                    if idx >= len(frame_boundaries) - 1:
                        raise ValueError("디코딩한 프레임 수가 원본 표시 시각 수와 다릅니다.")
                    t_ms = (frame_boundaries[idx] - frame_boundaries[0]) * 1000.0
                elif use_container_timestamps:
                    pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    t_ms = pos_ms if pos_ms > prev_t else (idx * dt_ms)
                else:
                    t_ms = idx * dt_ms
                prev_t = t_ms
                pending = decoder.submit(cap.read)
                yield idx, t_ms, frame
                idx += 1

        with ThreadPoolExecutor(max_workers=1) as decoder:
            return _run_partial_analysis_stream(
                frame_iter=_video_gen(),
                fps=fps,
                orig_width=orig_w,
                orig_height=orig_h,
                video_label=str(path_obj),
                viewing=view_cfg,
                pse=pse_cfg,
                mask_cfg=m_cfg,
                device=dev,
                collect_physical_stats=collect_physical_stats,
                collect_masks=collect_masks,
                detector_cache=detector_cache,
                hazard_types=hazard_types,
                on_frame=on_frame, frame_boundaries=frame_boundaries,
            )
    finally:
        cap.release()


def evaluate_video_pse_risk(
    video_path: str | Path,
    *,
    viewing: ViewingConfig | None = None,
    pse: PSEConfig | None = None,
    device: str | torch.device | None = None,
) -> pd.DataFrame:
    """One-call helper returning the structured interval summary DataFrame for `video_path`."""
    return analyze_video(
        video_path,
        viewing=viewing,
        pse=pse,
        device=device,
        collect_physical_stats=False,
        collect_masks=False,
    ).intervals_df
