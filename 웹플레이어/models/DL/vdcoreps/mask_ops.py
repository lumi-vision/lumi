"""Exact-pixel partial hazard mask assembly (`base` mode only, zero outward expansion) & linear-light dimming (`mask_ops.py`).

Implements `(2-a)` (`base` mode only) and `(3-a)` (exact hazard-pixel dimming only):
  - No outward spatial dilation, no Gaussian blur cushion, no guided-filter spillover.
  - `W_t(y, x) = 1.0` (`255`) strictly on detected core hazard pixels `M_core`, and `0.0` (`0`)
    everywhere else.
  - Preserves temporal `0.20s` cosine Fade-in/out run-boundary tail anchors so `alpha_t` and
    `beta_{R,t}` transition smoothly at hazard interval boundaries without sudden brightness steps.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
import torch

from .config import (
    LABEL_RED_EXTENDED,
    LABEL_RED_FLASH,
    PartialMaskConfig,
    PartialVideoAnalysisResult,
    ViewingGeometry,
    mask_to_spans,
)

# Exact IEC 61966-2-1 8-bit sRGB <-> linear light lookup tables
_SRGB_U8_NORM = np.arange(256, dtype=np.float64) / 255.0
_SRGB_TO_LIN_F32 = np.where(
    _SRGB_U8_NORM <= 0.04045,
    _SRGB_U8_NORM / 12.92,
    ((_SRGB_U8_NORM + 0.055) / 1.055) ** 2.4,
).astype(np.float32)

_LIN16_GRID = np.linspace(0.0, 1.0, 65536, dtype=np.float64)
_LIN16_SRGB = np.where(
    _LIN16_GRID <= 0.0031308,
    _LIN16_GRID * 12.92,
    1.055 * np.power(np.maximum(_LIN16_GRID, 1e-12), 1.0 / 2.4) - 0.055,
)
_LIN16_TO_SRGB_U8 = np.clip(np.rint(_LIN16_SRGB * 255.0), 0.0, 255.0).astype(np.uint8)


def pack_bool_mask_2d(mask: torch.Tensor | np.ndarray) -> np.ndarray:
    """Bit-pack a `(H, W)` boolean mask along axis `-1` into `(H, ceil(W / 8))` `uint8`."""
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().to(dtype=torch.uint8, device="cpu").numpy()
    else:
        arr = np.asarray(mask, dtype=np.uint8)
    return np.packbits(arr, axis=-1)


def unpack_bool_masks_3d(packed: np.ndarray, width: int) -> np.ndarray:
    """Unpack `(B, H, ceil(W / 8))` `uint8` bit-planes into `(B, H, width)` `bool`."""
    if packed.shape[0] == 0:
        return np.zeros((0, packed.shape[1], width), dtype=bool)
    return np.unpackbits(packed, axis=-1)[..., :width].astype(bool)


def temporal_sliding_or_packed(packed_3d: np.ndarray, radius_frames: int) -> np.ndarray:
    """Exact 1D sliding-window bitwise OR over `[t - radius_frames, t + radius_frames]` in O(T) time."""
    n_frames = packed_3d.shape[0]
    if n_frames <= 1 or radius_frames <= 0:
        return packed_3d.copy()

    r = int(radius_frames)
    win = 2 * r + 1
    fwd = np.empty_like(packed_3d)
    bwd = np.empty_like(packed_3d)

    for i in range(n_frames):
        if i % win == 0:
            fwd[i] = packed_3d[i]
        else:
            np.bitwise_or(fwd[i - 1], packed_3d[i], out=fwd[i])

    for i in range(n_frames - 1, -1, -1):
        if (i + 1) % win == 0 or i == n_frames - 1:
            bwd[i] = packed_3d[i]
        else:
            np.bitwise_or(bwd[i + 1], packed_3d[i], out=bwd[i])

    out = np.empty_like(packed_3d)
    for t in range(n_frames):
        lo = 0 if t < r else (t - r)
        hi = (n_frames - 1) if (t + r >= n_frames) else (t + r)
        if (lo // win) < (hi // win):
            np.bitwise_or(bwd[lo], fwd[hi], out=out[t])
        elif lo % win == 0:
            out[t] = fwd[hi]
        else:
            out[t] = bwd[lo]
    return out


def timed_or_packed(masks, times, before, after):
    out = np.empty_like(masks)
    left = np.searchsorted(times, times - before)
    right = np.searchsorted(times, times + after, side="right")
    for i, (a, b) in enumerate(zip(left, right)):
        out[i] = np.bitwise_or.reduce(masks[a:b], axis=0)
    return out


def temporal_bridge_spans_packed(
    packed_3d: np.ndarray,
    spans: Sequence[tuple[int, int]],
    max_gap_frames: int, *, times=None, gap_seconds=None,
) -> np.ndarray:
    """Close internal per-pixel temporal gaps `<= max_gap_frames` inside active `spans` and prevent zero dropouts."""
    if packed_3d.shape[0] == 0 or not spans:
        return packed_3d.copy()

    out = packed_3d.copy()
    r_close = max(0, int(max_gap_frames) // 2)

    for s_idx, e_idx in spans:
        if e_idx < s_idx:
            continue
        seg = out[s_idx : e_idx + 1]
        seg_len = seg.shape[0]

        if times is not None and seg_len >= 3:
            local = times[s_idx:e_idx + 1]
            radius = gap_seconds / 2
            dilated = timed_or_packed(seg, local, radius, radius)
            closed = ~timed_or_packed(~dilated, local, radius, radius)
            np.bitwise_or(seg, closed, out=seg)
        elif r_close > 0 and seg_len >= 3:
            pad_shape = (r_close, seg.shape[1], seg.shape[2])
            zeros_pad = np.zeros(pad_shape, dtype=np.uint8)
            padded = np.concatenate([zeros_pad, seg, zeros_pad], axis=0)
            dilated = temporal_sliding_or_packed(padded, r_close)
            inv_dil = np.bitwise_not(dilated)
            inv_eroded = temporal_sliding_or_packed(inv_dil, r_close)
            closed = np.bitwise_not(inv_eroded)[r_close : r_close + seg_len]
            np.bitwise_or(seg, closed, out=seg)

        non_empty = np.flatnonzero(np.any(seg != 0, axis=(1, 2)))
        if len(non_empty) > 0 and len(non_empty) < seg_len:
            for local_i in range(seg_len):
                if not np.any(seg[local_i]):
                    pos = int(np.searchsorted(non_empty, local_i))
                    if pos <= 0:
                        nearest = int(non_empty[0])
                    elif pos >= len(non_empty):
                        nearest = int(non_empty[-1])
                    else:
                        left_i = int(non_empty[pos - 1])
                        right_i = int(non_empty[pos])
                        if times is None:
                            nearest = left_i if local_i - left_i <= right_i - local_i else right_i
                        else:
                            t = times[s_idx + local_i]
                            nearest = left_i if t - times[s_idx + left_i] <= times[s_idx + right_i] - t else right_i
                    seg[local_i] = seg[nearest]

    return out


def clean_speckles_packed(
    packed_3d: np.ndarray,
    active_frame_mask: np.ndarray,
    width: int,
    min_cc_area_px: int = 80,
) -> np.ndarray:
    """Remove isolated `< min_cc_area_px` noise speckles from packed core masks."""
    out = packed_3d.copy()
    min_area = int(min_cc_area_px)
    if packed_3d.shape[0] == 0 or min_area <= 1:
        return out

    h = packed_3d.shape[1]
    total_px = h * width
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for idx in np.flatnonzero(active_frame_mask):
        if not np.any(out[idx]):
            continue
        m_u8 = np.unpackbits(out[idx], axis=-1)[..., :width]
        fg_px = int(m_u8.sum())
        if fg_px == 0 or fg_px >= total_px:
            continue

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
        if n_lbl <= 2:
            continue

        areas = stats[:, cv2.CC_STAT_AREA]
        small_flags = areas[1:] < min_area
        if not np.any(small_flags):
            continue

        small_sum = int(areas[1:][small_flags].sum())
        if small_sum >= int(0.04 * total_px):
            closed = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, close_k)
            n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            if n_c <= 2:
                out[idx] = np.packbits(closed, axis=-1)
                continue
            areas_c = stats_c[:, cv2.CC_STAT_AREA]
            keep_lut = np.zeros(n_c, dtype=np.uint8)
            valid_c = areas_c[1:] >= min_area
            if np.any(valid_c):
                keep_lut[1:][valid_c] = 1
            else:
                keep_lut[1 + int(np.argmax(areas_c[1:]))] = 1
            cleaned = keep_lut[lbl_c]
        else:
            keep_lut = np.zeros(n_lbl, dtype=np.uint8)
            valid_fg = ~small_flags
            if np.any(valid_fg):
                keep_lut[1:][valid_fg] = 1
            else:
                keep_lut[1 + int(np.argmax(areas[1:]))] = 1
            cleaned = keep_lut[labels]

        out[idx] = np.packbits(cleaned, axis=-1)

    return out


def build_exact_weight_masks_u8(
    packed_core: np.ndarray,
    active_frame_mask: np.ndarray,
    geometry: ViewingGeometry,
    fps: float,
    mask_cfg: PartialMaskConfig = PartialMaskConfig(),
    *,
    hold_run_tails: bool = False, times=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct `(T, ana_h, ana_w)` exact-pixel `uint8` (`0` or `255`) masks and `(T,)` `active_mask_area`.

    Zero outward spatial expansion (`(3-a)`): dims strictly the detected core hazard pixels.
    Keeps `0.20s` cosine temporal fade-in/out run-boundary tails (`base` mode only).
    """
    n_frames = packed_core.shape[0]
    ana_h, ana_w = geometry.height, geometry.width
    spatial_u8 = np.zeros((n_frames, ana_h, ana_w), dtype=np.uint8)
    if n_frames == 0:
        return spatial_u8, np.zeros(0, dtype=np.float32)

    active_indices = np.flatnonzero(active_frame_mask)
    if len(active_indices) == 0:
        return spatial_u8, np.zeros(n_frames, dtype=np.float32)

    # Exact core pixels only: 255 on hazard pixels, 0 everywhere else (0-pixel outward expansion)
    core_active = unpack_bool_masks_3d(packed_core[active_indices], ana_w)
    spatial_u8[active_indices] = core_active.astype(np.uint8) * np.uint8(255)

    clean_fps = float(fps) if (fps > 0.0 and math.isfinite(fps)) else 30.0
    fade_frames = (
        max(3, int(round(mask_cfg.temporal_fade_sec * clean_fps)))
        if mask_cfg.temporal_fade_sec > 0.0
        else 0
    )

    out_u8 = spatial_u8.copy()
    inactive_mask = ~active_frame_mask

    if times is not None and fade_frames > 0 and not hold_run_tails:
        fade = mask_cfg.temporal_fade_sec
        for src in active_indices:
            left, right = np.searchsorted(times, (times[src] - fade, times[src] + fade))
            for dst in np.flatnonzero(inactive_mask[left:right]) + left:
                weight = .5 * (1 + math.cos(math.pi * abs(times[dst] - times[src]) / fade))
                np.maximum(out_u8[dst], np.rint(spatial_u8[src] * weight).astype(np.uint8), out=out_u8[dst])
    elif fade_frames > 0 and not hold_run_tails and np.any(inactive_mask):
        steps = np.arange(1, fade_frames + 1, dtype=np.float64)
        cos_weights = 0.5 * (1.0 + np.cos(math.pi * steps / float(fade_frames + 1)))

        for d, cw in enumerate(cos_weights, start=1):
            w_scale = float(cw)
            if w_scale <= 0.0:
                continue
            dst_fwd = inactive_mask[d:]
            if np.any(dst_fwd):
                scaled_fwd = np.rint(spatial_u8[:-d][dst_fwd].astype(np.float32) * w_scale).astype(np.uint8)
                out_u8[d:][dst_fwd] = np.maximum(out_u8[d:][dst_fwd], scaled_fwd)

            dst_bwd = inactive_mask[:-d]
            if np.any(dst_bwd):
                scaled_bwd = np.rint(spatial_u8[d:][dst_bwd].astype(np.float32) * w_scale).astype(np.uint8)
                out_u8[:-d][dst_bwd] = np.maximum(out_u8[:-d][dst_bwd], scaled_bwd)

    if hold_run_tails and fade_frames > 0:
        runs = mask_to_spans(active_frame_mask)
        for s_run, e_run in runs:
            start_anchor = spatial_u8[s_run]
            if np.any(start_anchor):
                entry_start = max(0, s_run - fade_frames)
                if entry_start < s_run:
                    np.maximum(
                        out_u8[entry_start:s_run],
                        start_anchor[None, :, :],
                        out=out_u8[entry_start:s_run],
                    )

            end_anchor = spatial_u8[e_run]
            if np.any(end_anchor):
                tail_end = min(n_frames, e_run + fade_frames + 1)
                if e_run + 1 < tail_end:
                    np.maximum(
                        out_u8[e_run + 1 : tail_end],
                        end_anchor[None, :, :],
                        out=out_u8[e_run + 1 : tail_end],
                    )

    active_area = (out_u8.astype(np.float64).mean(axis=(1, 2)) / 255.0).astype(np.float32)
    return out_u8, active_area


def build_mode_weight_masks(
    res: PartialVideoAnalysisResult,
    *,
    hold_run_tails: bool = True,
    mask_config: PartialMaskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact-pixel `(weight_masks_u8, active_mask_area)` (`base` mode only) from Pass 1."""
    if res.packed_hazards is None:
        raise ValueError(
            "`res.packed_hazards` is None; run `analyze_video(..., collect_masks=True)` in Pass 1."
        )

    cfg = mask_config or res.mask_config
    in_confirmed = res.frame_metrics_df["is_dangerous"].to_numpy(dtype=bool)
    return build_exact_weight_masks_u8(
        packed_core=res.packed_hazards.confirmed_core_packed,
        active_frame_mask=in_confirmed,
        geometry=res.geometry,
        fps=res.fps,
        mask_cfg=cfg,
        hold_run_tails=hold_run_tails,
    )


def build_red_mode_weight_masks(
    res: PartialVideoAnalysisResult,
    *,
    hold_run_tails: bool = True,
    mask_config: PartialMaskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact-pixel dedicated red-hazard `(red_weight_masks_u8, red_active_mask_area)` (`base` mode)."""
    if res.packed_hazards is None:
        raise ValueError(
            "`res.packed_hazards` is None; run `analyze_video(..., collect_masks=True)` in Pass 1."
        )

    cfg = mask_config or res.mask_config
    red_interval_mask = (
        res.frame_masks[LABEL_RED_FLASH] | res.frame_masks[LABEL_RED_EXTENDED]
    )
    packed = (
        res.packed_hazards.red_confirmed_core_packed
        if res.packed_hazards.red_confirmed_core_packed is not None
        else res.packed_hazards.confirmed_core_packed
    )
    return build_exact_weight_masks_u8(
        packed_core=packed,
        active_frame_mask=red_interval_mask,
        geometry=res.geometry,
        fps=res.fps,
        mask_cfg=cfg,
        hold_run_tails=hold_run_tails,
    )


def upsample_weight_mask(
    mask_u8: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Upsample exact `(ana_h, ana_w)` `uint8` mask to `(target_height, target_width)` `float32` `[0, 1]`."""
    mx = int(mask_u8.max())
    if mx == 0:
        return np.zeros((target_height, target_width), dtype=np.float32)
    if int(mask_u8.min()) == 255:
        return np.ones((target_height, target_width), dtype=np.float32)
    if mask_u8.shape == (target_height, target_width):
        return mask_u8.astype(np.float32) * (1.0 / 255.0)
    up_u8 = cv2.resize(mask_u8, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    return up_u8.astype(np.float32) * (1.0 / 255.0)


def apply_partial_linear_dimming_bgr(
    bgr_u8: np.ndarray,
    alpha_lin: float,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """Apply Formula A `M(y, x) = 1 - W(y, x) * (1 - alpha_lin)` in exact IEC 61966-2-1 linear light."""
    a = float(np.clip(alpha_lin, 0.0, 1.0))
    if a >= 0.9999:
        return bgr_u8
    mx = int(mask_u8.max())
    if mx == 0:
        return bgr_u8

    h, w = bgr_u8.shape[:2]
    if int(mask_u8.min()) == 255:
        c_lin_dim = np.clip(_SRGB_TO_LIN_F32 * a, 0.0, 1.0)
        idx16 = np.rint(c_lin_dim * 65535.0).astype(np.int32)
        lut_u8 = _LIN16_TO_SRGB_U8[idx16]
        return cv2.LUT(bgr_u8, lut_u8)

    w_map = upsample_weight_mask(mask_u8, target_width=w, target_height=h)
    mult = (1.0 - w_map * (1.0 - a))[:, :, None]
    bgr_lin = _SRGB_TO_LIN_F32[bgr_u8]
    dim_lin = np.clip(bgr_lin * mult, 0.0, 1.0)
    idx16 = np.rint(dim_lin * 65535.0).astype(np.int32)
    return _LIN16_TO_SRGB_U8[idx16]


def apply_partial_b2_dimming_bgr(
    bgr_u8: np.ndarray,
    alpha_lin: float,
    mask_gb_u8: np.ndarray,
    beta_red_lin: float = 1.0,
    mask_r_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Apply 2-mask channel-separated B2 partial dimming (`1-b`) in exact IEC 61966-2-1 linear light."""
    a_gb = float(np.clip(alpha_lin, 0.0, 1.0))
    b_r = float(np.clip(beta_red_lin, 0.0, 1.0))

    has_gb = (a_gb < 0.9999) and (int(mask_gb_u8.max()) > 0)
    has_r = (b_r < 0.9999) and (mask_r_u8 is not None) and (int(mask_r_u8.max()) > 0)

    if not has_gb and not has_r:
        return bgr_u8
    if not has_r:
        return apply_partial_linear_dimming_bgr(bgr_u8, a_gb, mask_gb_u8)

    assert mask_r_u8 is not None
    h, w = bgr_u8.shape[:2]

    gb_full = (not has_gb) or (int(mask_gb_u8.min()) == 255)
    r_full = int(mask_r_u8.min()) == 255
    if gb_full and r_full:
        eff_gb = a_gb if has_gb else 1.0
        eff_r = eff_gb * b_r
        lut_gb = _LIN16_TO_SRGB_U8[
            np.rint(np.clip(_SRGB_TO_LIN_F32 * eff_gb, 0.0, 1.0) * 65535.0).astype(np.int32)
        ]
        lut_r = _LIN16_TO_SRGB_U8[
            np.rint(np.clip(_SRGB_TO_LIN_F32 * eff_r, 0.0, 1.0) * 65535.0).astype(np.int32)
        ]
        lut_bgr = np.empty((1, 256, 3), dtype=np.uint8)
        lut_bgr[0, :, 0] = lut_gb
        lut_bgr[0, :, 1] = lut_gb
        lut_bgr[0, :, 2] = lut_r
        return cv2.LUT(bgr_u8, lut_bgr)

    if has_gb:
        w_gb = upsample_weight_mask(mask_gb_u8, target_width=w, target_height=h)
        m_gb = 1.0 - w_gb * np.float32(1.0 - a_gb)
    else:
        m_gb = np.ones((h, w), dtype=np.float32)

    w_r = upsample_weight_mask(mask_r_u8, target_width=w, target_height=h)
    m_r = m_gb * (1.0 - w_r * np.float32(1.0 - b_r))

    bgr_lin = _SRGB_TO_LIN_F32[bgr_u8].copy()
    bgr_lin[..., 0] *= m_gb
    bgr_lin[..., 1] *= m_gb
    bgr_lin[..., 2] *= m_r
    idx16 = np.rint(np.clip(bgr_lin, 0.0, 1.0) * 65535.0).astype(np.int32)
    return _LIN16_TO_SRGB_U8[idx16]


__all__ = [
    "pack_bool_mask_2d",
    "unpack_bool_masks_3d",
    "temporal_sliding_or_packed",
    "temporal_bridge_spans_packed",
    "clean_speckles_packed",
    "build_exact_weight_masks_u8",
    "build_mode_weight_masks",
    "build_red_mode_weight_masks",
    "upsample_weight_mask",
    "apply_partial_linear_dimming_bgr",
    "apply_partial_b2_dimming_bgr",
]
