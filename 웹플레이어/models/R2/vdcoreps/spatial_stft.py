"""Option A: 2-Scale Batched 2D STFT + Parseval Michelson Contrast + Static(40%)/Dynamic(25%) Pattern Detector.

Pure-GPU frequency-domain spatial pattern detector (`spatial_stft.py`) supporting:
1. **Dual Contrast Criteria (`itur` vs. `ofcom`)**:
   - `itur`  (ITU-R BT.1702-3): `L_min < 160 -> dL >= 20 cd/m^2`; `L_min >= 160 -> C_M > 1/17`.
   - `ofcom` (Ofcom / Wilkins): `L_max >= 50 cd/m^2` AND `C_M >= 0.40`.
2. **2-Scale Overlapping Batched 2D `rfft2`** (Coarse ~4.5 deg + Fine ~2.15 deg).
3. **3-Part Anti-Edge / Anti-Texture Spectral Gate** (`S_total`, `S_band`, sub-harmonic valley).
4. **Parseval Band-Limited Michelson Contrast** bounded strictly in `[0, 1]`.
5. **Static (>40%) vs. Dynamic (>25%) Pattern Motion Discrimination** via Fourier Shift Theorem:
   - Complex cross-power peak phase shift `Delta_phi = arg(F_t(k0) * conj(F_{t-1}(k0)))`
     -> temporal drift rate `f_drift = (|Delta_phi| / (2*pi)) * fps [Hz]`.
   - Supplemented by dominant orientation rotation rate (`|Delta_theta| * fps`), masked pixel
     luminance difference `median(|L_t - L_{t-1}|)` (catching exact integer-period aliasing &
     parallel drift), and mask translation IoU.
   - Tight exact-pixel mask extraction (`prob_map >= stft_prob_threshold` intersected strictly with
     local contrast support, zero outward bloat).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import PSEConfig, PartialMaskConfig, ViewingGeometry
from models.lumi_common.photometry import resolve_device
from .spatial import separable_max_min_2d

PatternContrastCriterion = Literal["itur", "ofcom"]


@dataclass(slots=True)
class _STFTScaleCache:
    """Precomputed patch grid, 2D Hann window, and angular-frequency masks for one STFT scale."""

    name: str
    patch_size: int
    ys: list[int]
    xs: list[int]
    n_y: int
    n_x: int
    f_lo_eval: float
    f_hi_eval: float
    f_lo_wedge: float
    window_2d: torch.Tensor
    window_sq_sum: float
    rfft_mult: torch.Tensor
    f_rad: torch.Tensor
    theta: torch.Tensor
    fx_cpd: torch.Tensor
    fy_cpd: torch.Tensor
    core_band_mask: torch.Tensor
    full_band_mask: torch.Tensor
    wedge_band_mask: torch.Tensor
    df_cpd: float
    weight_denom: torch.Tensor
    patch_flat_idx: torch.Tensor


def _build_grid_starts(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, max(1, stride)))
    last = length - patch_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _morph_close_2d(mask_2d: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0 or not bool(mask_2d.any().item()):
        return mask_2d
    r = int(radius)
    k = 2 * r + 1
    pad2 = 2 * r
    x = mask_2d.to(torch.float32).unsqueeze(0).unsqueeze(0)
    x_pad = F.pad(x, (pad2, pad2, pad2, pad2), mode="replicate")
    d_h = F.max_pool2d(x_pad, kernel_size=(1, k), stride=1)
    dilated = F.max_pool2d(d_h, kernel_size=(k, 1), stride=1)
    e_h = -F.max_pool2d(-dilated, kernel_size=(1, k), stride=1)
    eroded = -F.max_pool2d(-e_h, kernel_size=(k, 1), stride=1)
    return mask_2d | (eroded[0, 0] > 0.5)


class STFTMichelsonPatternDetector:
    """Pure-GPU 2-Scale Batched 2D STFT + Parseval Michelson + Static(40%)/Dynamic(25%) detector."""

    def __init__(
        self,
        geometry: ViewingGeometry,
        pse: PSEConfig = PSEConfig(),
        device: torch.device | None = None,
        mask_config: PartialMaskConfig | None = None,
        fps: float = 30.0,
    ) -> None:
        self.geom = geometry
        self.pse = pse
        self.device = resolve_device(device)
        self.mask_cfg = mask_config or PartialMaskConfig()
        self.fps: float = float(fps) if (fps > 0.0 and math.isfinite(fps)) else 30.0

        self.contrast_criterion: PatternContrastCriterion = self.mask_cfg.pattern_contrast_criterion
        self.ofcom_lum_max_min: float = float(self.mask_cfg.ofcom_lum_max_min_cd_m2)
        self.ofcom_michelson_min: float = float(self.mask_cfg.ofcom_michelson_min)
        self.peak_total_ratio_min: float = float(self.mask_cfg.stft_peak_total_ratio_min)
        self.peak_band_ratio_min: float = float(self.mask_cfg.stft_peak_band_ratio_min)
        self.subharm_prom_min: float = float(self.mask_cfg.stft_subharmonic_prominence_min)
        self.allow_radial_wedge_growth: bool = bool(self.mask_cfg.stft_allow_radial_wedge_growth)
        self.prob_threshold: float = float(self.mask_cfg.stft_prob_threshold)
        self.enable_dynamic_pattern: bool = bool(self.mask_cfg.enable_dynamic_pattern)

        w, h = geometry.width, geometry.height
        ppd_max = max(geometry.px_per_deg_x, geometry.px_per_deg_y)
        self.ppd = float(geometry.px_per_deg_ring)
        self.pool_radius = max(3, int(round(0.55 * ppd_max)))

        min_dim = min(w, h)
        p_coarse = int(round(4.5 * self.ppd))
        p_coarse = max(48, min(96, p_coarse, min_dim))
        p_coarse -= p_coarse % 2

        p_fine = int(round(2.15 * self.ppd))
        p_fine = max(28, min(48, p_fine, p_coarse))
        p_fine -= p_fine % 2

        self._coarse = self._build_scale_cache(
            name="coarse",
            patch_size=p_coarse,
            stride=max(16, p_coarse // 2),
            f_lo_eval=self.pse.pattern_cpd_min,
            f_hi_eval=min(4.4, self.pse.pattern_cpd_max),
            f_lo_wedge=0.35,
        )
        self._fine = self._build_scale_cache(
            name="fine",
            patch_size=p_fine,
            stride=max(10, p_fine // 2),
            f_lo_eval=max(self.pse.pattern_cpd_min, 2.8),
            f_hi_eval=self.pse.pattern_cpd_max,
            f_lo_wedge=0.0,
        )

        sigma = max(0.0, float(self.mask_cfg.pattern_antialias_sigma_px))
        self._aa_sigma = sigma
        if sigma > 0.15:
            k_r = max(1, int(math.ceil(2.5 * sigma)))
            coords = torch.arange(-k_r, k_r + 1, dtype=torch.float32, device=self.device)
            g = torch.exp(-0.5 * (coords / sigma) ** 2)
            g = g / g.sum()
            self._aa_r = k_r
            self._aa_kh = g.view(1, 1, 1, 2 * k_r + 1)
            self._aa_kv = g.view(1, 1, 2 * k_r + 1, 1)
        else:
            self._aa_r = 0
            self._aa_kh = None
            self._aa_kv = None

        self._graph = None
        self._graph_disabled = False
        self._has_wedge = bool(self._coarse.wedge_band_mask.any().item())

        # Previous-frame motion state for Fourier phase-shift static vs. dynamic discrimination
        self._prev_lum_motion: torch.Tensor | None = None
        self._prev_coarse_spec: torch.Tensor | None = None
        self._prev_fine_spec: torch.Tensor | None = None
        self._prev_coarse_th0: torch.Tensor | None = None
        self._prev_fine_th0: torch.Tensor | None = None
        self._prev_valid_mask_np: np.ndarray | None = None
        self._prev_static_cache: tuple[bool, float, int, float, torch.Tensor] | None = None

    def set_fps(self, fps: float) -> None:
        self.fps = float(fps) if (fps > 0.0 and math.isfinite(fps)) else 30.0

    def reset(self) -> None:
        self._prev_lum_motion = None
        self._prev_coarse_spec = None
        self._prev_fine_spec = None
        self._prev_coarse_th0 = None
        self._prev_fine_th0 = None
        self._prev_valid_mask_np = None
        self._prev_static_cache = None

    def _build_scale_cache(
        self,
        *,
        name: str,
        patch_size: int,
        stride: int,
        f_lo_eval: float,
        f_hi_eval: float,
        f_lo_wedge: float,
    ) -> _STFTScaleCache:
        w, h = self.geom.width, self.geom.height
        p = int(patch_size)
        ys = _build_grid_starts(h, p, stride)
        xs = _build_grid_starts(w, p, stride)

        h1 = torch.hann_window(p, periodic=False, dtype=torch.float32, device=self.device)
        win_2d = torch.outer(h1, h1)
        win_sq_sum = float((win_2d * win_2d).sum().item())

        fy_1d = torch.fft.fftfreq(p, d=1.0, device=self.device) * self.geom.px_per_deg_y
        fx_1d = torch.fft.rfftfreq(p, d=1.0, device=self.device) * self.geom.px_per_deg_x
        fy_2d, fx_2d = torch.meshgrid(fy_1d, fx_1d, indexing="ij")
        f_rad = torch.hypot(fy_2d, fx_2d)
        theta = torch.remainder(torch.atan2(fy_2d, fx_2d), math.pi)

        rw = p // 2 + 1
        rfft_mult = torch.full((1, p, rw), 2.0, dtype=torch.float32, device=self.device)
        rfft_mult[:, :, 0] = 1.0
        if p % 2 == 0:
            rfft_mult[:, :, -1] = 1.0

        df_cpd = 0.5 * (self.geom.px_per_deg_x + self.geom.px_per_deg_y) / float(p)
        core_band = (f_rad >= f_lo_eval - 0.35 * df_cpd) & (f_rad <= f_hi_eval + 0.35 * df_cpd)
        core_band[0, 0] = False

        full_band = (f_rad >= self.pse.pattern_cpd_min - 0.35 * df_cpd) & (
            f_rad <= self.pse.pattern_cpd_max + 0.35 * df_cpd
        )
        full_band[0, 0] = False

        if f_lo_wedge > 0.0:
            wedge_band = (f_rad >= f_lo_wedge) & (f_rad < self.pse.pattern_cpd_min - 0.35 * df_cpd)
            wedge_band[0, 0] = False
        else:
            wedge_band = torch.zeros_like(core_band)

        dy = torch.arange(p, dtype=torch.long, device=self.device)
        dx = torch.arange(p, dtype=torch.long, device=self.device)
        gy_off, gx_off = torch.meshgrid(dy, dx, indexing="ij")
        base_off = (gy_off * w + gx_off).reshape(-1)

        origins = torch.tensor(
            [y0 * w + x0 for y0 in ys for x0 in xs],
            dtype=torch.long,
            device=self.device,
        )
        patch_flat_idx = origins[:, None] + base_off[None, :]

        oa_win = torch.clamp(win_2d, min=0.05)
        denom_flat = torch.zeros(h * w, dtype=torch.float32, device=self.device)
        ones_w = oa_win.reshape(1, -1).expand(len(origins), -1).reshape(-1)
        denom_flat.scatter_add_(0, patch_flat_idx.reshape(-1), ones_w)
        weight_denom = torch.clamp(denom_flat.view(h, w), min=1e-6)

        return _STFTScaleCache(
            name=name,
            patch_size=p,
            ys=ys,
            xs=xs,
            n_y=len(ys),
            n_x=len(xs),
            f_lo_eval=f_lo_eval,
            f_hi_eval=f_hi_eval,
            f_lo_wedge=f_lo_wedge,
            window_2d=win_2d,
            window_sq_sum=win_sq_sum,
            rfft_mult=rfft_mult,
            f_rad=f_rad,
            theta=theta,
            fx_cpd=fx_2d,
            fy_cpd=fy_2d,
            core_band_mask=core_band,
            full_band_mask=full_band,
            wedge_band_mask=wedge_band,
            df_cpd=df_cpd,
            weight_denom=weight_denom,
            patch_flat_idx=patch_flat_idx,
        )

    def _antialias(self, lum: torch.Tensor) -> torch.Tensor:
        if self._aa_r <= 0 or self._aa_kh is None or self._aa_kv is None:
            return lum
        r = self._aa_r
        x = lum.unsqueeze(0).unsqueeze(0)
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), self._aa_kh)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), self._aa_kv)
        return x[0, 0]

    def compute_contrast_mask(self, lum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(contrast_mask_bool, michelson_map)` under active `contrast_criterion`."""
        lum_4d = lum.unsqueeze(0).unsqueeze(0)
        l_max_loc, l_min_loc = separable_max_min_2d(lum_4d, self.pool_radius)
        dl_loc = torch.clamp(l_max_loc - l_min_loc, min=0.0)
        c_mich = dl_loc / torch.clamp(l_max_loc + l_min_loc, min=1e-6)

        if self.contrast_criterion == "ofcom":
            mask = (l_max_loc >= self.ofcom_lum_max_min) & (c_mich >= self.ofcom_michelson_min)
        else:
            mask = torch.where(
                l_min_loc < self.pse.dark_lum_limit_cd_m2,
                dl_loc >= self.pse.delta_lum_min_cd_m2,
                c_mich > self.pse.bright_michelson_min,
            )
        return mask, c_mich

    def _eval_scale_patches(
        self,
        lum_aa: torch.Tensor,
        lum_raw: torch.Tensor,
        sc: _STFTScaleCache,
        *,
        eval_wedge: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Vectorized GPU 2D STFT + 3-Part Spectral Gate + Parseval Michelson Contrast on one scale."""
        p = sc.patch_size
        n_p = sc.n_y * sc.n_x
        flat_aa = lum_aa.reshape(-1)
        flat_raw = lum_raw.reshape(-1)

        patches_aa = flat_aa[sc.patch_flat_idx].view(n_p, p, p)
        patches_raw = flat_raw[sc.patch_flat_idx].view(n_p, p, p)

        w_sq = sc.window_2d * sc.window_2d
        l_mean = (patches_raw * w_sq).sum(dim=(1, 2)) / max(sc.window_sq_sum, 1e-6)
        l_max_p = patches_raw.amax(dim=(1, 2))
        l_min_p = patches_raw.amin(dim=(1, 2))
        half_swing_p = 0.5 * torch.clamp(l_max_p - l_min_p, min=0.0)

        centered = (patches_aa - l_mean[:, None, None]) * sc.window_2d[None, :, :]
        spec = torch.fft.rfft2(centered)
        power_raw = (spec.real * spec.real + spec.imag * spec.imag) * sc.rfft_mult
        power_raw[:, 0, 0] = 0.0

        norm_factor = float(p * p) * max(sc.window_sq_sum, 1e-6)
        e_norm = power_raw / norm_factor

        total_ac = e_norm.sum(dim=(1, 2))
        band_ac = (e_norm * sc.full_band_mask[None, :, :]).sum(dim=(1, 2))

        def _score_band(band_mask: torch.Tensor, *, is_wedge: bool = False) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            n_bins = band_mask.shape[0] * band_mask.shape[1]
            bp_e = e_norm * band_mask[None, :, :]
            bp_flat = bp_e.reshape(n_p, n_bins)
            peak_val, peak_idx = bp_flat.max(dim=1)

            f_flat = sc.f_rad.reshape(-1)
            th_flat = sc.theta.reshape(-1)
            fx_flat = sc.fx_cpd.reshape(-1)
            fy_flat = sc.fy_cpd.reshape(-1)

            f0 = f_flat[peak_idx]
            th0 = th_flat[peak_idx]
            fx0 = fx_flat[peak_idx]
            fy0 = fy_flat[peak_idx]

            r_lobe = 1.65 * sc.df_cpd
            d_pos = torch.hypot(
                sc.fx_cpd[None, :, :] - fx0[:, None, None],
                sc.fy_cpd[None, :, :] - fy0[:, None, None],
            )
            d_neg = torch.hypot(
                sc.fx_cpd[None, :, :] + fx0[:, None, None],
                sc.fy_cpd[None, :, :] + fy0[:, None, None],
            )
            in_fund = (torch.minimum(d_pos, d_neg) <= r_lobe) & (sc.f_rad[None, :, :] > 0.0)

            in_harm = torch.zeros_like(in_fund)
            for m_h in (2.0, 3.0, 4.0, 5.0):
                d_hm = torch.minimum(
                    torch.hypot(
                        sc.fx_cpd[None, :, :] - m_h * fx0[:, None, None],
                        sc.fy_cpd[None, :, :] - m_h * fy0[:, None, None],
                    ),
                    torch.hypot(
                        sc.fx_cpd[None, :, :] + m_h * fx0[:, None, None],
                        sc.fy_cpd[None, :, :] + m_h * fy0[:, None, None],
                    ),
                )
                in_harm |= d_hm <= 1.85 * sc.df_cpd

            d_orth_a = torch.hypot(
                sc.fx_cpd[None, :, :] + fy0[:, None, None],
                sc.fy_cpd[None, :, :] - fx0[:, None, None],
            )
            d_orth_b = torch.hypot(
                sc.fx_cpd[None, :, :] - fy0[:, None, None],
                sc.fy_cpd[None, :, :] + fx0[:, None, None],
            )
            in_orth_zone = (torch.minimum(d_orth_a, d_orth_b) <= 2.0 * sc.df_cpd) & band_mask[None, :, :]
            e_orth_peak = (e_norm * in_orth_zone).amax(dim=(1, 2))
            has_orth_twin = e_orth_peak >= (0.35 * torch.clamp(peak_val, min=1e-9))
            in_orth = in_orth_zone & has_orth_twin[:, None, None]

            e_fund = (e_norm * in_fund).sum(dim=(1, 2))
            in_signal = in_fund | in_harm | in_orth
            e_signal = (e_norm * in_signal).sum(dim=(1, 2))
            e_signal_in_band = (e_norm * (in_signal & sc.full_band_mask[None, :, :])).sum(dim=(1, 2))

            s_total = e_signal / torch.clamp(total_ac, min=1e-6)
            denom_band = band_ac if not is_wedge else torch.clamp(
                (e_norm * (sc.full_band_mask | sc.wedge_band_mask)[None, :, :]).sum(dim=(1, 2)),
                min=1e-6,
            )
            s_band = (
                e_signal_in_band / torch.clamp(denom_band, min=1e-6)
                if not is_wedge
                else (
                    e_norm * (in_signal & (sc.full_band_mask | sc.wedge_band_mask)[None, :, :])
                ).sum(dim=(1, 2))
                / torch.clamp(denom_band, min=1e-6)
            )

            d_ang = (
                torch.remainder(sc.theta[None, :, :] - th0[:, None, None] + 0.5 * math.pi, math.pi)
                - 0.5 * math.pi
            )
            same_orient = d_ang.abs() <= math.radians(22.0)
            sub_radial = (
                (sc.f_rad[None, :, :] >= 0.35 * f0[:, None, None])
                & (sc.f_rad[None, :, :] <= 0.72 * f0[:, None, None])
                & (~in_fund)
            )
            sub_mask = same_orient & sub_radial
            sub_cnt = sub_mask.float().sum(dim=(1, 2))
            sub_mean = (e_norm * sub_mask).sum(dim=(1, 2)) / torch.clamp(sub_cnt, min=1.0)
            sub_max = (e_norm * sub_mask).amax(dim=(1, 2))
            prom_ok = torch.where(
                sub_cnt >= 1.0,
                (peak_val >= self.subharm_prom_min * sub_mean) & (peak_val >= 0.85 * sub_max),
                torch.ones_like(peak_val, dtype=torch.bool),
            )

            a_fund = torch.sqrt(torch.clamp(2.0 * e_fund, min=0.0))
            a_sig_rms = torch.sqrt(torch.clamp(e_signal, min=0.0))
            a_eff = torch.minimum(torch.maximum(a_fund, a_sig_rms), half_swing_p)
            dl_band = 2.0 * a_eff
            l_max_band = torch.minimum(l_max_p, l_mean + a_eff)
            l_min_band = torch.maximum(l_min_p, torch.clamp(l_mean - a_eff, min=0.0))
            cm_band = torch.clamp(l_max_band - l_min_band, min=0.0) / torch.clamp(
                l_max_band + l_min_band, min=1e-6
            )

            if self.contrast_criterion == "ofcom":
                contrast_ok = (l_max_band >= self.ofcom_lum_max_min) & (
                    cm_band >= self.ofcom_michelson_min
                )
            else:
                contrast_ok = torch.where(
                    l_min_band < self.pse.dark_lum_limit_cd_m2,
                    dl_band >= self.pse.delta_lum_min_cd_m2,
                    cm_band > self.pse.bright_michelson_min,
                )

            st_thr = max(0.32, self.peak_total_ratio_min + 0.08) if is_wedge else self.peak_total_ratio_min
            sb_thr = max(0.38, self.peak_band_ratio_min + 0.08) if is_wedge else self.peak_band_ratio_min
            passed = (
                (peak_val > 1e-4)
                & (s_total >= st_thr)
                & (s_band >= sb_thr)
                & prom_ok
                & contrast_ok
            )
            return passed, f0, th0, s_total, s_band, cm_band, dl_band, peak_idx

        passed, f0, th0, s_tot, s_bnd, cm_b, dl_b, pk_idx = _score_band(sc.core_band_mask, is_wedge=False)
        out: dict[str, torch.Tensor] = {
            "spec": spec,
            "passed": passed.view(sc.n_y, sc.n_x),
            "peak_idx": pk_idx.view(sc.n_y, sc.n_x),
            "f0": f0.view(sc.n_y, sc.n_x),
            "th0": th0.view(sc.n_y, sc.n_x),
            "s_total": s_tot.view(sc.n_y, sc.n_x),
            "s_band": s_bnd.view(sc.n_y, sc.n_x),
            "cm_band": cm_b.view(sc.n_y, sc.n_x),
            "dl_band": dl_b.view(sc.n_y, sc.n_x),
            "mean_power": e_norm.mean(dim=0),
        }
        if eval_wedge and self._has_wedge:
            w_pass, w_f0, w_th0, w_st, _, w_cm, _, w_pk = _score_band(sc.wedge_band_mask, is_wedge=True)
            out["wedge_passed"] = w_pass.view(sc.n_y, sc.n_x)
            out["wedge_peak_idx"] = w_pk.view(sc.n_y, sc.n_x)
            out["wedge_f0"] = w_f0.view(sc.n_y, sc.n_x)
            out["wedge_th0"] = w_th0.view(sc.n_y, sc.n_x)
            out["wedge_s_total"] = w_st.view(sc.n_y, sc.n_x)
            out["wedge_cm_band"] = w_cm.view(sc.n_y, sc.n_x)
        return out

    def _compute_scale_phase_motion(
        self,
        cur_spec: torch.Tensor,
        prev_spec: torch.Tensor | None,
        active_mask_2d: torch.Tensor,
        peak_idx_2d: torch.Tensor,
        cur_th0_2d: torch.Tensor,
        prev_th0_2d: torch.Tensor | None,
    ) -> tuple[list[float], list[float]]:
        """Fourier Shift Theorem complex cross-power peak phase drift (Hz) & orientation delta (deg/s)."""
        if prev_spec is None or not bool(active_mask_2d.any().item()):
            return [], []

        n_p = cur_spec.shape[0]
        flat_active = active_mask_2d.reshape(n_p)
        idx_active = torch.nonzero(flat_active, as_tuple=False).squeeze(-1)
        if idx_active.numel() == 0:
            return [], []

        pk_flat = peak_idx_2d.reshape(n_p)[idx_active]
        cur_flat = cur_spec.reshape(n_p, -1)[idx_active, pk_flat]
        prev_flat = prev_spec.reshape(n_p, -1)[idx_active, pk_flat]

        cur_pow = cur_flat.real * cur_flat.real + cur_flat.imag * cur_flat.imag
        prev_pow = prev_flat.real * prev_flat.real + prev_flat.imag * prev_flat.imag
        valid = (cur_pow > 1e-4) & (prev_pow >= 0.10 * cur_pow)

        drift_list: list[float] = []
        if bool(valid.any().item()):
            cross = cur_flat[valid] * torch.conj(prev_flat[valid])
            dphi = torch.angle(cross).abs()  # [0, pi]
            drift_hz = (dphi / (2.0 * math.pi)) * self.fps
            drift_list = drift_hz.cpu().tolist()

        orient_list: list[float] = []
        if prev_th0_2d is not None:
            ct = cur_th0_2d.reshape(n_p)[idx_active]
            pt = prev_th0_2d.reshape(n_p)[idx_active]
            dth = (torch.remainder(ct - pt + 0.5 * math.pi, math.pi) - 0.5 * math.pi).abs()
            dth_dps = (dth * (180.0 / math.pi)) * self.fps
            orient_list = dth_dps.cpu().tolist()

        return drift_list, orient_list

    def _overlap_add_patch_map(
        self,
        sc: _STFTScaleCache,
        patch_values: torch.Tensor,
    ) -> torch.Tensor:
        h, w = self.geom.height, self.geom.width
        oa_win = torch.clamp(sc.window_2d, min=0.05)
        vals_flat = patch_values.reshape(-1, 1) * oa_win.reshape(1, -1)
        acc = torch.zeros(h * w, dtype=torch.float32, device=self.device)
        acc.scatter_add_(0, sc.patch_flat_idx.reshape(-1), vals_flat.reshape(-1))
        return acc.view(h, w) / sc.weight_denom

    def _propagate_radial_wedges(
        self,
        core_grid: np.ndarray,
        wedge_grid: np.ndarray,
        core_th0: np.ndarray,
        wedge_th0: np.ndarray,
    ) -> np.ndarray:
        if not np.any(core_grid) or not np.any(wedge_grid):
            return np.zeros_like(core_grid, dtype=bool)

        k3 = np.ones((3, 3), dtype=np.uint8)
        bridged = cv2.dilate(core_grid.astype(np.uint8), k3, iterations=1)
        n_cc, cc_labels, _, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

        ny, nx = core_grid.shape
        out_wedges = np.zeros((ny, nx), dtype=bool)

        for lbl in range(1, n_cc):
            seed_core = core_grid & (cc_labels == lbl)
            n_seed = int(seed_core.sum())
            if n_seed < 4:
                continue

            visited = np.zeros((ny, nx), dtype=bool)
            q: deque[tuple[int, int]] = deque()
            seed_frontier = cc_labels == lbl
            for r, c in zip(*np.where(seed_frontier)):
                if core_grid[r, c] or wedge_grid[r, c]:
                    if wedge_grid[r, c] and not core_grid[r, c]:
                        visited[r, c] = True
                    q.append((int(r), int(c)))

            while q:
                r, c = q.popleft()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < ny and 0 <= nc < nx:
                            if wedge_grid[nr, nc] and not core_grid[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                q.append((nr, nc))

            n_w = int(visited.sum())
            if n_w == 0:
                continue

            all_angles = np.concatenate([core_th0[seed_core], wedge_th0[visited]])
            r_orient_all = float(np.abs(np.mean(np.exp(2j * all_angles))))
            if (n_seed >= 12 and r_orient_all < 0.92) or (n_w >= 12 and r_orient_all < 0.72):
                out_wedges |= visited

        return out_wedges

    def _extract_valid_pattern_components(
        self,
        cand_mask_u8: np.ndarray,
        f0_map_np: np.ndarray,
        th0_map_np: np.ndarray,
        active_grid_pts: list[tuple[float, float, float, float]],
    ) -> tuple[float, int, float, np.ndarray]:
        """Filter connected components by `>= pattern_min_pairs` and return `(eff_area, best_pairs, best_cpd, valid_mask)`."""
        h, w = cand_mask_u8.shape
        total_px = float(h * w)
        if not np.any(cand_mask_u8):
            return 0.0, 0, 0.0, np.zeros((h, w), dtype=bool)

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand_mask_u8, connectivity=8)
        valid_mask = np.zeros((h, w), dtype=bool)
        best_pairs = 0
        best_cpd = 0.0
        px_x = float(self.geom.px_per_deg_x)
        px_y = float(self.geom.px_per_deg_y)

        for lbl in range(1, n_lbl):
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_px < max(64, int(0.015 * total_px)):
                continue
            comp = labels == lbl
            ys, xs = np.where(comp)
            f_vals = f0_map_np[comp]
            f_pos = f_vals[f_vals > 0.25]
            if f_pos.size == 0:
                continue
            f_dom = float(np.median(f_pos))
            th_vals = th0_map_np[comp][f_vals > 0.25]

            z_mean = np.mean(np.exp(2j * th_vals))
            r_orient = float(np.abs(z_mean))
            th_mean = 0.5 * float(np.angle(z_mean)) % math.pi

            if r_orient >= 0.55:
                proj_deg = (xs * math.cos(th_mean)) / px_x + (ys * math.sin(th_mean)) / px_y
                q_lo, q_hi = np.quantile(proj_deg, [0.02, 0.98])
                span_deg = max(0.0, float(q_hi - q_lo))
                est_pairs = int(math.floor(f_dom * span_deg + 1e-6))
            else:
                cx = float(np.mean(xs))
                cy = float(np.mean(ys))
                dx_deg = (xs - cx) / px_x
                dy_deg = (ys - cy) / px_y
                r_deg = np.hypot(dx_deg, dy_deg)
                alpha = np.arctan2(dy_deg, dx_deg)

                th_sub = th0_map_np[ys, xs]
                rad_align = float(np.mean(np.abs(np.cos(th_sub - alpha))))
                r_lo, r_hi = np.quantile(r_deg, [0.02, 0.98])
                r_span = max(0.0, float(r_hi - r_lo))
                r_med = float(np.median(r_deg))

                a_bins = np.floor(((alpha + math.pi) / (2.0 * math.pi)) * 36.0).astype(np.int32)
                a_bins = np.clip(a_bins, 0, 35)
                ang_cov_rad = 2.0 * math.pi * (float(np.unique(a_bins).size) / 36.0)
                arc_span_deg = ang_cov_rad * max(r_med, 0.5)

                if rad_align >= 0.55:
                    est_pairs = int(math.floor(f_dom * r_span + 1e-6))
                else:
                    wedge_n_est = 0.0
                    in_comp_ests: list[float] = []
                    for py_c, px_c, fp, _ in active_grid_pts:
                        iy = int(np.clip(round(py_c), 0, h - 1))
                        ix = int(np.clip(round(px_c), 0, w - 1))
                        if comp[iy, ix] and fp > 0.25:
                            rp = math.hypot((px_c - cx) / px_x, (py_c - cy) / px_y)
                            if rp >= 0.35:
                                in_comp_ests.append(fp * ang_cov_rad * rp)
                    if in_comp_ests:
                        wedge_n_est = float(np.median(in_comp_ests))
                    est_pairs = int(
                        math.floor(max(f_dom * r_span, f_dom * arc_span_deg, wedge_n_est) + 1e-6)
                    )

            if est_pairs >= self.pse.pattern_min_pairs:
                valid_mask |= comp
                if est_pairs > best_pairs:
                    best_pairs = est_pairs
                    best_cpd = max(self.pse.pattern_cpd_min, min(self.pse.pattern_cpd_max, f_dom))

        eff_area = float(valid_mask.mean())
        return eff_area, best_pairs, best_cpd, valid_mask

    def _spectra(self, lum):
        filtered = self._antialias(lum)
        coarse = self._eval_scale_patches(
            filtered, lum, self._coarse, eval_wedge=self.allow_radial_wedge_growth
        )
        fine = self._eval_scale_patches(filtered, lum, self._fine)
        return coarse, fine

    def _frame_spectra(self, lum):
        # Capture only the stateless, fixed-size FFTs and band scoring. Motion
        # history, thresholds and the per-frame decision stay outside the graph.
        if not lum.is_cuda or self._graph_disabled or torch.is_grad_enabled():
            return self._spectra(lum)
        if self._graph is None:
            try:
                with torch.cuda.device(lum.device):
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        sample = lum.clone()
                        for _ in range(3):
                            self._spectra(sample)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        outputs = self._spectra(sample)
                    self._graph = graph, sample, outputs
            except RuntimeError:
                # Eager execution is also supported on drivers without FFT capture.
                self._graph_disabled = True
                return self._spectra(lum)

        graph, sample, outputs = self._graph
        sample.copy_(lum)
        graph.replay()
        # Replay overwrites graph storage. The next frame needs these two
        # tensors from the previous frame for phase and orientation changes.
        return tuple({**out, "spec": out["spec"].clone(), "th0": out["th0"].clone()} for out in outputs)

    def _run_frame(
        self,
        lum: torch.Tensor,
        *,
        close_scale: float | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[bool, bool, float, int, float, float, torch.Tensor, dict[str, object] | None]:
        """Inspect `lum` and return `(is_static, is_dynamic, eff_area, pairs, cpd, drift_hz, mask_t, diag)`."""
        h, w = lum.shape
        empty_mask = torch.zeros((h, w), dtype=torch.bool, device=self.device)
        eff_close = self.mask_cfg.pattern_close_scale if close_scale is None else float(close_scale)

        # Identical static frame shortcut (strictly static -> is_dynamic=False, drift_hz=0.0,
        # while still preserving cached >25% candidate mask for stepped/counterphase motion bridging)
        if (
            not return_diagnostics
            and self._prev_lum_motion is not None
            and self._prev_static_cache is not None
            and float((lum - self._prev_lum_motion).abs().max().item()) < 0.5
        ):
            is_st, ea, bp, bc, m_t = self._prev_static_cache
            return is_st, False, ea, bp, bc, 0.0, m_t, None

        contrast_mask, michelson_map = self.compute_contrast_mask(lum)
        fine_contrast_area = float(contrast_mask.float().mean().item())

        min_area_gate = (
            self.pse.dynamic_pattern_area_min
            if self.enable_dynamic_pattern
            else self.pse.pattern_area_min
        )
        min_fast_exit = 0.12 if self.allow_radial_wedge_growth else (0.75 * min_area_gate)
        if fine_contrast_area < min_fast_exit:
            diag = None
            if return_diagnostics:
                diag = {
                    "contrast_mask": contrast_mask.cpu().numpy(),
                    "michelson_map": michelson_map.cpu().numpy(),
                    "stft_score_map": np.zeros((h, w), dtype=np.float32),
                    "cm_band_map": np.zeros((h, w), dtype=np.float32),
                    "f0_map": np.zeros((h, w), dtype=np.float32),
                    "coarse_power": None,
                    "fine_power": None,
                    "coarse_f_rad": self._coarse.f_rad.cpu().numpy(),
                    "fine_f_rad": self._fine.f_rad.cpu().numpy(),
                    "contrast_area": fine_contrast_area,
                    "is_moving": False,
                    "is_static": False,
                    "is_dynamic": False,
                    "drift_hz": 0.0,
                    "orient_dps": 0.0,
                    "med_lum_diff": 0.0,
                    "mask_iou": 1.0,
                }
            self._prev_lum_motion = lum.clone()
            self._prev_coarse_spec = None
            self._prev_fine_spec = None
            self._prev_coarse_th0 = None
            self._prev_fine_th0 = None
            self._prev_valid_mask_np = None
            self._prev_static_cache = (False, fine_contrast_area, 0, 0.0, empty_mask)
            return False, False, fine_contrast_area, 0, 0.0, 0.0, empty_mask, diag

        c_res, f_res = self._frame_spectra(lum)

        c_pass_np = c_res["passed"].cpu().numpy()
        f_pass_np = f_res["passed"].cpu().numpy()
        c_wedge_np = np.zeros_like(c_pass_np, dtype=bool)
        if self.allow_radial_wedge_growth and "wedge_passed" in c_res:
            c_wedge_np = self._propagate_radial_wedges(
                core_grid=c_pass_np,
                wedge_grid=c_res["wedge_passed"].cpu().numpy(),
                core_th0=c_res["th0"].cpu().numpy(),
                wedge_th0=c_res["wedge_th0"].cpu().numpy(),
            )

        has_c = bool(np.any(c_pass_np) or np.any(c_wedge_np))
        has_f = bool(np.any(f_pass_np))
        if not has_c and not has_f:
            diag = None
            if return_diagnostics:
                diag = {
                    "contrast_mask": contrast_mask.cpu().numpy(),
                    "michelson_map": michelson_map.cpu().numpy(),
                    "stft_score_map": np.zeros((h, w), dtype=np.float32),
                    "cm_band_map": np.zeros((h, w), dtype=np.float32),
                    "f0_map": np.zeros((h, w), dtype=np.float32),
                    "coarse_power": c_res["mean_power"].cpu().numpy(),
                    "fine_power": f_res["mean_power"].cpu().numpy(),
                    "coarse_f_rad": self._coarse.f_rad.cpu().numpy(),
                    "fine_f_rad": self._fine.f_rad.cpu().numpy(),
                    "contrast_area": fine_contrast_area,
                    "is_moving": False,
                    "is_static": False,
                    "is_dynamic": False,
                    "drift_hz": 0.0,
                    "orient_dps": 0.0,
                    "med_lum_diff": 0.0,
                    "mask_iou": 1.0,
                }
            self._prev_lum_motion = lum.clone()
            self._prev_coarse_spec = c_res["spec"].detach()
            self._prev_fine_spec = f_res["spec"].detach()
            self._prev_coarse_th0 = c_res["th0"].detach()
            self._prev_fine_th0 = f_res["th0"].detach()
            self._prev_valid_mask_np = None
            self._prev_static_cache = (False, fine_contrast_area, 0, 0.0, empty_mask)
            return False, False, fine_contrast_area, 0, 0.0, 0.0, empty_mask, diag

        c_active = c_res["passed"].float()
        c_f0_grid = c_res["f0"] * c_active
        c_th0_cos = torch.cos(2.0 * c_res["th0"]) * c_active
        c_th0_sin = torch.sin(2.0 * c_res["th0"]) * c_active
        c_cm_grid = c_res["cm_band"] * c_active
        c_st_grid = c_res["s_total"] * c_active

        if np.any(c_wedge_np):
            w_t = torch.from_numpy(c_wedge_np).to(self.device, dtype=torch.float32)
            c_active = torch.clamp(c_active + w_t, 0.0, 1.0)
            c_f0_grid = c_f0_grid + c_res["wedge_f0"] * w_t
            c_th0_cos = c_th0_cos + torch.cos(2.0 * c_res["wedge_th0"]) * w_t
            c_th0_sin = c_th0_sin + torch.sin(2.0 * c_res["wedge_th0"]) * w_t
            c_cm_grid = c_cm_grid + c_res["wedge_cm_band"] * w_t
            c_st_grid = c_st_grid + c_res["wedge_s_total"] * w_t

        f_active = f_res["passed"].float()
        f_f0_grid = f_res["f0"] * f_active
        f_th0_cos = torch.cos(2.0 * f_res["th0"]) * f_active
        f_th0_sin = torch.sin(2.0 * f_res["th0"]) * f_active
        f_cm_grid = f_res["cm_band"] * f_active
        f_st_grid = f_res["s_total"] * f_active

        c_prob = self._overlap_add_patch_map(self._coarse, c_active)
        f_prob = self._overlap_add_patch_map(self._fine, f_active)
        prob_map = torch.maximum(c_prob, f_prob)

        use_fine = f_prob >= c_prob
        c_f0_map = self._overlap_add_patch_map(self._coarse, c_f0_grid) / torch.clamp(c_prob, min=1e-4)
        f_f0_map = self._overlap_add_patch_map(self._fine, f_f0_grid) / torch.clamp(f_prob, min=1e-4)
        f0_map = torch.where(use_fine, f_f0_map, c_f0_map) * (prob_map >= self.prob_threshold).float()

        c_cos_m = self._overlap_add_patch_map(self._coarse, c_th0_cos)
        c_sin_m = self._overlap_add_patch_map(self._coarse, c_th0_sin)
        f_cos_m = self._overlap_add_patch_map(self._fine, f_th0_cos)
        f_sin_m = self._overlap_add_patch_map(self._fine, f_th0_sin)
        cos_m = torch.where(use_fine, f_cos_m, c_cos_m)
        sin_m = torch.where(use_fine, f_sin_m, c_sin_m)
        th0_map = torch.remainder(0.5 * torch.atan2(sin_m, cos_m), math.pi)

        c_cm_map = self._overlap_add_patch_map(self._coarse, c_cm_grid) / torch.clamp(c_prob, min=1e-4)
        f_cm_map = self._overlap_add_patch_map(self._fine, f_cm_grid) / torch.clamp(f_prob, min=1e-4)
        cm_band_map = torch.where(use_fine, f_cm_map, c_cm_map) * (prob_map >= self.prob_threshold).float()

        c_st_map = self._overlap_add_patch_map(self._coarse, c_st_grid) / torch.clamp(c_prob, min=1e-4)
        f_st_map = self._overlap_add_patch_map(self._fine, f_st_grid) / torch.clamp(f_prob, min=1e-4)
        st_score_map = torch.where(use_fine, f_st_map, c_st_map) * (prob_map >= self.prob_threshold).float()

        # Tight exact-pixel contrast support (`(3-a)`): only bridge dark troughs between adjacent stripes
        r_close = max(2, int(round(max(0.42, eff_close) * self.pool_radius)))
        closed_contrast = _morph_close_2d(contrast_mask, r_close)

        if np.any(c_wedge_np):
            w_prob = self._overlap_add_patch_map(
                self._coarse, torch.from_numpy(c_wedge_np).to(self.device, dtype=torch.float32)
            )
            r_close_w = max(r_close, int(round(0.95 * self.pool_radius)))
            closed_wedge = _morph_close_2d(contrast_mask, r_close_w)
            cand_mask = ((prob_map >= self.prob_threshold) & closed_contrast) | (
                (w_prob >= max(0.42, self.prob_threshold)) & closed_wedge
            )
        else:
            cand_mask = (prob_map >= self.prob_threshold) & closed_contrast

        active_pts: list[tuple[float, float, float, float]] = []
        c_f0_np = c_res["f0"].cpu().numpy()
        c_th0_np = c_res["th0"].cpu().numpy()
        for r, c in zip(*np.where(c_pass_np)):
            py_c = self._coarse.ys[r] + 0.5 * self._coarse.patch_size
            px_c = self._coarse.xs[c] + 0.5 * self._coarse.patch_size
            active_pts.append((py_c, px_c, float(c_f0_np[r, c]), float(c_th0_np[r, c])))
        if np.any(c_wedge_np):
            wf0_np = c_res["wedge_f0"].cpu().numpy()
            wth0_np = c_res["wedge_th0"].cpu().numpy()
            for r, c in zip(*np.where(c_wedge_np)):
                py_c = self._coarse.ys[r] + 0.5 * self._coarse.patch_size
                px_c = self._coarse.xs[c] + 0.5 * self._coarse.patch_size
                active_pts.append((py_c, px_c, float(wf0_np[r, c]), float(wth0_np[r, c])))

        eff_area, best_pairs, best_cpd, valid_mask_np = self._extract_valid_pattern_components(
            cand_mask.to(torch.uint8).cpu().numpy(),
            f0_map.cpu().numpy(),
            th0_map.cpu().numpy(),
            active_pts,
        )

        # -------------------------------------------------------------------
        # Frame-to-Frame Motion Discrimination (`(4-a)`: Static >40% vs Dynamic >25%)
        # -------------------------------------------------------------------
        is_moving = False
        med_drift_hz = 0.0
        med_orient_dps = 0.0
        med_lum_diff = 0.0
        mask_iou = 1.0

        if (
            self.enable_dynamic_pattern
            and self._prev_lum_motion is not None
            and best_pairs >= self.pse.pattern_min_pairs
            and eff_area > self.pse.dynamic_pattern_area_min
            and np.any(valid_mask_np)
        ):
            # 1) Fourier Shift Theorem peak phase drift across active coarse & fine patches
            c_drifts, c_orients = self._compute_scale_phase_motion(
                c_res["spec"],
                self._prev_coarse_spec,
                c_res["passed"],
                c_res["peak_idx"],
                c_res["th0"],
                self._prev_coarse_th0,
            )
            f_drifts, f_orients = self._compute_scale_phase_motion(
                f_res["spec"],
                self._prev_fine_spec,
                f_res["passed"],
                f_res["peak_idx"],
                f_res["th0"],
                self._prev_fine_th0,
            )
            if np.any(c_wedge_np) and "wedge_peak_idx" in c_res:
                w_bool_t = torch.from_numpy(c_wedge_np).to(self.device)
                w_drifts, w_orients = self._compute_scale_phase_motion(
                    c_res["spec"],
                    self._prev_coarse_spec,
                    w_bool_t,
                    c_res["wedge_peak_idx"],
                    c_res["wedge_th0"],
                    self._prev_coarse_th0,
                )
            else:
                w_drifts, w_orients = [], []

            all_drifts = c_drifts + f_drifts + w_drifts
            all_orients = c_orients + f_orients + w_orients
            if all_drifts:
                med_drift_hz = float(np.median(all_drifts))
            if all_orients:
                med_orient_dps = float(np.median(all_orients))

            # 2) Masked pixel luminance difference safeguard (catches integer-period aliasing & counterphase)
            valid_t = torch.from_numpy(valid_mask_np).to(self.device)
            diff_vals = (lum - self._prev_lum_motion).abs()[valid_t]
            if diff_vals.numel() > 0:
                med_lum_diff = float(torch.median(diff_vals).item())

            # 3) Spatial mask shift IoU safeguard (when previous frame also had a pattern mask)
            if self._prev_valid_mask_np is not None and np.any(self._prev_valid_mask_np):
                inter = int(np.logical_and(valid_mask_np, self._prev_valid_mask_np).sum())
                union = int(np.logical_or(valid_mask_np, self._prev_valid_mask_np).sum())
                mask_iou = float(inter) / float(max(union, 1))

            is_moving = (
                (med_drift_hz >= self.pse.dynamic_pattern_drift_hz_min)
                or (med_orient_dps >= self.pse.dynamic_pattern_orient_dps_min)
                or (med_lum_diff >= self.pse.dynamic_pattern_lum_diff_min_cd_m2)
                or (mask_iou < self.pse.dynamic_pattern_mask_iou_max)
            )

        has_pairs = best_pairs >= self.pse.pattern_min_pairs
        has_dyn_area = bool(
            self.enable_dynamic_pattern
            and has_pairs
            and (eff_area > self.pse.dynamic_pattern_area_min)
        )
        is_dynamic = bool(has_dyn_area and is_moving)
        is_static = bool(
            has_pairs
            and (not is_dynamic)
            and (eff_area > self.pse.pattern_area_min)
        )
        # Retain exact pixel mask whenever frame qualifies for static (>40%) OR dynamic candidate (>25%),
        # so stepped/counterphase dynamic runs (e.g. 12fps anime on twos, 7.5Hz reversal) keep exact masks
        # across 1-3 duplicate frames bridged in pipeline-level motion closing.
        keep_mask = is_static or has_dyn_area
        valid_mask_t = (
            torch.from_numpy(valid_mask_np).to(self.device) if keep_mask else empty_mask
        )

        # Update motion state for next frame
        self._prev_lum_motion = lum.clone()
        self._prev_coarse_spec = c_res["spec"].detach()
        self._prev_fine_spec = f_res["spec"].detach()
        self._prev_coarse_th0 = c_res["th0"].detach()
        self._prev_fine_th0 = f_res["th0"].detach()
        self._prev_valid_mask_np = valid_mask_np if np.any(valid_mask_np) else None
        static_if_frozen = bool(has_pairs and (eff_area > self.pse.pattern_area_min))
        self._prev_static_cache = (
            static_if_frozen,
            eff_area,
            best_pairs,
            best_cpd,
            torch.from_numpy(valid_mask_np).to(self.device) if (static_if_frozen or has_dyn_area) else empty_mask,
        )

        diag_out: dict[str, object] | None = None
        if return_diagnostics:
            diag_out = {
                "contrast_mask": contrast_mask.cpu().numpy(),
                "michelson_map": michelson_map.cpu().numpy(),
                "stft_score_map": st_score_map.cpu().numpy(),
                "prob_map": prob_map.cpu().numpy(),
                "cm_band_map": cm_band_map.cpu().numpy(),
                "f0_map": f0_map.cpu().numpy(),
                "coarse_power": c_res["mean_power"].cpu().numpy(),
                "fine_power": f_res["mean_power"].cpu().numpy(),
                "coarse_f_rad": self._coarse.f_rad.cpu().numpy(),
                "fine_f_rad": self._fine.f_rad.cpu().numpy(),
                "contrast_area": fine_contrast_area,
                "coarse_pass_count": int(c_pass_np.sum()),
                "fine_pass_count": int(f_pass_np.sum()),
                "wedge_pass_count": int(c_wedge_np.sum()),
                "is_moving": is_moving,
                "is_static": is_static,
                "is_dynamic": is_dynamic,
                "drift_hz": med_drift_hz,
                "orient_dps": med_orient_dps,
                "med_lum_diff": med_lum_diff,
                "mask_iou": mask_iou,
            }

        return is_static, is_dynamic, eff_area, best_pairs, best_cpd, med_drift_hz, valid_mask_t, diag_out

    def inspect_frame(self, lum: torch.Tensor) -> tuple[bool, float, int, float]:
        is_st, is_dy, ea, bp, bc, _, _, _ = self._run_frame(
            lum, close_scale=self.mask_cfg.pattern_close_scale, return_diagnostics=False
        )
        return (is_st or is_dy), ea, bp, bc

    def inspect_frame_with_mask(
        self, lum: torch.Tensor, close_scale: float | None = None
    ) -> tuple[bool, float, int, float, torch.Tensor]:
        is_st, is_dy, ea, bp, bc, _, mask_t, _ = self._run_frame(
            lum, close_scale=close_scale, return_diagnostics=False
        )
        return (is_st or is_dy), ea, bp, bc, mask_t

    def inspect_frame_with_motion(
        self, lum: torch.Tensor, close_scale: float | None = None
    ) -> tuple[bool, bool, float, int, float, float, torch.Tensor]:
        """Return `(is_static, is_dynamic, eff_area, best_pairs, best_cpd, drift_hz, mask_t)`."""
        is_st, is_dy, ea, bp, bc, drift_hz, mask_t, _ = self._run_frame(
            lum, close_scale=close_scale, return_diagnostics=False
        )
        return is_st, is_dy, ea, bp, bc, drift_hz, mask_t

    def inspect_frame_diagnostics(
        self, lum: torch.Tensor, close_scale: float | None = None
    ) -> tuple[bool, float, int, float, torch.Tensor, dict[str, object]]:
        is_st, is_dy, ea, bp, bc, _, mask_t, diag = self._run_frame(
            lum, close_scale=close_scale, return_diagnostics=True
        )
        assert diag is not None
        return (is_st or is_dy), ea, bp, bc, mask_t, diag


__all__ = [
    "PatternContrastCriterion",
    "STFTMichelsonPatternDetector",
]
