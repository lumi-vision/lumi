"""Model-specific spatial settings and mask outputs."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from models.lumi_common.config import (
    FPSWindowSpec, IntervalRecord, PackedHazardBuffers,
    TemporalConfig, TransitionEvent, VideoAnalysisResult, ViewingConfig, ViewingGeometry,
    ViewingProfile, mask_to_spans, LABEL_INTERSECTION, LABEL_LUM_EXTENDED, LABEL_LUM_FLASH,
    LABEL_RED_EXTENDED, LABEL_RED_FLASH, LABEL_SAFE, LABEL_SCENE_TRANSITION,
)

LABEL_PATTERN: str = "공간 패턴"


ALL_HAZARD_LABELS: tuple[str, ...] = (
    LABEL_LUM_FLASH,
    LABEL_INTERSECTION,
    LABEL_SCENE_TRANSITION,
    LABEL_RED_FLASH,
    LABEL_LUM_EXTENDED,
    LABEL_RED_EXTENDED,
    LABEL_PATTERN,
)


@dataclass(frozen=True, slots=True)
class PSEConfig(TemporalConfig):
    pattern_score_min: float = 0.8  # Bundled pattern_regnet.pt threshold, checked on load.



@dataclass(frozen=True, slots=True)
class PartialMaskConfig:
    """Exact-pixel partial hazard mask (`base`-only, zero outward expansion)."""

    temporal_window_sec: float = 0.16
    temporal_fade_sec: float = 0.20
    extended_bridge_sec: float = 1.00
    min_cc_area_px: int = 80
    flash_min_reversals_1s: int = 4
    flash_residual_area_cap: float = 0.18
    fullscreen_scene_transition: bool = True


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
