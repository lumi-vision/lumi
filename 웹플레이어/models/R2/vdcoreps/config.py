"""Model-specific spatial settings and mask outputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Literal

import cv2
import numpy as np
from models.lumi_common.config import (
    FPSWindowSpec as BaseWindow, IntervalRecord, PackedHazardBuffers,
    TemporalConfig, TransitionEvent, VideoAnalysisResult, ViewingConfig, ViewingGeometry,
    ViewingProfile, mask_to_spans, LABEL_INTERSECTION, LABEL_LUM_EXTENDED, LABEL_LUM_FLASH,
    LABEL_RED_EXTENDED, LABEL_RED_FLASH, LABEL_SAFE, LABEL_SCENE_TRANSITION,
)

LABEL_STATIC_PATTERN: str = "정적 공간 패턴"
LABEL_DYNAMIC_PATTERN: str = "동적 공간 패턴"


ALL_HAZARD_LABELS: tuple[str, ...] = (
    LABEL_LUM_FLASH,
    LABEL_INTERSECTION,
    LABEL_SCENE_TRANSITION,
    LABEL_RED_FLASH,
    LABEL_LUM_EXTENDED,
    LABEL_RED_EXTENDED,
    LABEL_STATIC_PATTERN,
    LABEL_DYNAMIC_PATTERN,
)

PatternDetectorMode = Literal["auto", "legacy", "enhanced", "stft_a"]
PatternContrastCriterion = Literal["itur", "ofcom"]


@dataclass(frozen=True, slots=True)
class PSEConfig(TemporalConfig):
    # Static (>40%) & Dynamic (>25%) spatial pattern parameters (ITU-R BT.1702-3 + Ofcom/Wilkins)
    pattern_area_min: float = 0.40          # Static pattern strictly > 40%
    dynamic_pattern_area_min: float = 0.25  # Dynamic pattern strictly > 25%
    dynamic_pattern_drift_hz_min: float = 0.50
    dynamic_pattern_orient_dps_min: float = 15.0
    dynamic_pattern_lum_diff_min_cd_m2: float = 8.0
    dynamic_pattern_mask_iou_max: float = 0.90
    pattern_hysteresis_cd_m2: float = 20.0
    pattern_cpd_min: float = 1.0
    pattern_cpd_max: float = 10.0
    pattern_min_pairs: int = 6              # > 5 light-dark pairs -> >= 6 pairs
    pattern_min_duration_sec: float = 0.5
    pattern_fft_energy_ratio_min: float = 0.35


@dataclass(frozen=True, slots=True)
class FPSWindowSpec(BaseWindow):
    n_static_0p5s: int

    @classmethod
    def from_fps(cls, fps: float, pse: PSEConfig = PSEConfig()) -> FPSWindowSpec:
        window = BaseWindow.from_fps(fps, pse)
        frames = max(1, math.ceil(pse.pattern_min_duration_sec * window.fps - 1e-6))
        return cls(**asdict(window), n_static_0p5s=frames)


@dataclass(frozen=True, slots=True)
class PartialMaskConfig:
    """Exact-pixel partial hazard mask (`base`-only, zero outward expansion) & STFT detector parameters."""

    temporal_window_sec: float = 0.16
    temporal_fade_sec: float = 0.20
    extended_bridge_sec: float = 1.00
    min_cc_area_px: int = 80
    flash_min_reversals_1s: int = 4
    flash_residual_area_cap: float = 0.18
    fullscreen_scene_transition: bool = True
    pattern_close_scale: float = 0.42
    enhanced_spatial_pattern: bool = False
    linear_offset_limit: float = 0.95
    linear_num_offsets: int = 15
    pattern_antialias_sigma_px: float = 0.60
    pattern_full_period_cv_max: float = 0.35
    pattern_min_parallel_lines: int = 2
    sobel_top_k_per_dir: int = 2
    enable_gabor_fallback: bool = True
    # Option A: 2-Scale Batched 2D STFT + Parseval Michelson Contrast + Static/Dynamic distinction
    pattern_detector_mode: PatternDetectorMode = "stft_a"
    pattern_contrast_criterion: PatternContrastCriterion = "itur"
    ofcom_lum_max_min_cd_m2: float = 50.0
    ofcom_michelson_min: float = 0.40
    stft_peak_total_ratio_min: float = 0.22
    stft_peak_band_ratio_min: float = 0.30
    stft_subharmonic_prominence_min: float = 1.60
    stft_allow_radial_wedge_growth: bool = True
    stft_prob_threshold: float = 0.36
    enable_dynamic_pattern: bool = True


@dataclass(slots=True)
class PartialVideoAnalysisResult(VideoAnalysisResult):
    """Extended `VideoAnalysisResult` with exact-pixel masks and masked physical stats."""

    mask_config: PartialMaskConfig = field(default_factory=PartialMaskConfig)
    l_max_cd_m2: float = 200.0
    weight_masks_u8: np.ndarray | None = None
    active_mask_area: np.ndarray | None = None
    packed_hazards: PackedHazardBuffers | None = None

    def get_frame_weight_mask(
        self,
        frame_idx: int,
        *,
        orig_resolution: bool = False,
    ) -> np.ndarray:
        """Return normalized `float32` exact mask `W_t` in `[0.0, 1.0]` for `frame_idx`."""
        if self.weight_masks_u8 is None:
            raise ValueError("`weight_masks_u8` is None (`collect_masks=False`).")
        if frame_idx < 0 or frame_idx >= self.total_frames:
            raise IndexError(f"Frame index {frame_idx} out of range [0, {self.total_frames}).")

        mask_u8 = self.weight_masks_u8[frame_idx]
        target_w = self.orig_width if orig_resolution else self.analysis_width
        target_h = self.orig_height if orig_resolution else self.analysis_height

        mx = int(mask_u8.max())
        if mx == 0:
            return np.zeros((target_h, target_w), dtype=np.float32)
        if int(mask_u8.min()) == 255:
            return np.ones((target_h, target_w), dtype=np.float32)
        if mask_u8.shape == (target_h, target_w):
            return mask_u8.astype(np.float32) * (1.0 / 255.0)

        up_u8 = cv2.resize(mask_u8, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return up_u8.astype(np.float32) * (1.0 / 255.0)
