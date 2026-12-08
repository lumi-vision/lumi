"""루미 1.2 (엔진 1.2.2). 격자 판정, 위험 영역 추적 감광, 포화 적색 보정 및 인코딩 후 전체 교차 재검사."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ("휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시", "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴")
V1_FLASHY = ("휘도 플래시", "적색 플래시", "휘도 연장", "적색 연장", "교집합", "빠른 장면 전환")
ANALYSIS_CHUNK_SECONDS = 20.0
MAX_ANALYSIS_WIDTH_PX = 640
# 시야각 1도 안에 들어가는 줄무늬 반복 횟수. 보정 마스크는 더 굵은 무늬까지 포함한다.
MASK_MIN_CYCLES_PER_DEGREE = 0.15
DETECTION_MIN_CYCLES_PER_DEGREE = 1.0
DIMMING_PERCENTAGES = tuple(range(10, 100, 10))
PATTERN_BLUR_MARGIN_SECONDS = 0.5


def _device(device):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError("루미 1.2는 CUDA GPU가 필요합니다.")
    if os.name == "nt" and (torch.version.cuda or "").startswith("12.") and not os.getenv("CUDA_PATH"):
        from importlib.metadata import PackageNotFoundError, distribution

        try:
            runtime = distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime")
        except PackageNotFoundError:
            pass
        else:
            if (runtime / "include" / "cuda_runtime.h").is_file():
                os.environ["CUDA_PATH"] = str(runtime)

    try:
        import cupy
    except (ImportError, OSError) as exc:
        raise ValueError("루미 1.2 실행 환경에 CUDA용 CuPy를 설치해 주세요.") from exc
    try:
        if not cupy.cuda.is_available():
            raise ValueError("CuPy에서 CUDA GPU를 사용할 수 없습니다.")
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        raise ValueError("루미 1.2 실행 환경의 CUDA 런타임을 확인해 주세요.") from exc
    return device


def _read_chunks(path, fps, ranges=None):
    """원본을 읽어 분석 폭(≤ 640)으로 줄인 BGR 조각 (시작 프레임, 조각) 을 차례로 낸다.
    ranges = [(a, b), …] 이면 그 프레임 범위만(나머지는 디코드만 하고 버림) — 재검사 가속."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    n = max(1, int(round(ANALYSIS_CHUNK_SECONDS * fps)))
    buf, start, i = [], None, 0
    inside = (lambda k: True) if ranges is None else (lambda k: any(a <= k < b for a, b in ranges))
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if inside(i):
                if start is None or (buf and start + len(buf) != i):
                    if buf:
                        yield start, np.stack(buf)
                    buf, start = [], i
                h, w = f.shape[:2]
                if w > MAX_ANALYSIS_WIDTH_PX:
                    f = cv2.resize(f, (MAX_ANALYSIS_WIDTH_PX, int(round(h * MAX_ANALYSIS_WIDTH_PX / w))), interpolation=cv2.INTER_AREA)
                buf.append(f)
                if len(buf) == n:
                    yield start, np.stack(buf); buf, start = [], None
            i += 1
        if buf:
            yield start, np.stack(buf)
    finally:
        cap.release()


def _dilate(mask, k):
    import numpy as np
    T = len(mask)
    cs = np.r_[0, np.cumsum(mask.astype(int))]
    i = np.arange(T)
    return (cs[np.minimum(T, i + k + 1)] - cs[np.maximum(0, i - k)]) > 0


def _g2(x, fps, f1, f2, pm, G, sig_unused=None, hazard_any=False, hazard_frames=None):
    """G2 픽셀 마스크(감광 비교 1·2 단계와 같은 정의): 위험 창에서 화면 전이와 같은 방향으로 전이했고 픽셀 자신이 1 초에 4 번
    (연장 구간 2 번) 이상 전이한 픽셀 ±0.25 초 · 패턴은 줄무늬 픽셀 · 채운 뒤 바깥만 부드럽게."""
    import cv2
    import numpy as np
    import torch
    from lumi_judge import grid_flash as GF
    from lumi_judge.grid_pattern import pixels_per_degree, VIEW_DEFAULT, GridPatternJudge
    from lumi_synth.measure import extended_flash
    T, h, w = x.shape[:3]
    ppd = float(pixels_per_degree(w, h, 0.0, VIEW_DEFAULT))
    hold = max(1, int(round(0.25 * fps)))
    xt = torch.from_numpy(np.ascontiguousarray(x)).cuda()

    def flash_mask(signed, r):
        e = r["transitions"]
        win = r["hazard_frames"].copy(); exw = np.zeros_like(win)
        ex = extended_flash(e, fps)
        if ex["extended_dangerous"]:
            exw = _dilate(ex["extended_frames"].astype(bool), int(round(5 * fps))) & ~win
            win |= exw
        M = np.zeros((T, h, w), np.float32)
        if not win.any():
            return M
        nz = (signed != 0).to(torch.int16)
        cs = torch.cat([torch.zeros_like(nz[:1]), torch.cumsum(nz, 0)])
        half = max(1, int(round(fps / 2)))
        for t in np.flatnonzero((e != 0) & win):
            lo = max(0, t - GF.concurrency_frames(fps) + 1)
            need = 2 if exw[t] else 4
            flick = (cs[min(T, t + half + 1)] - cs[max(0, t - half)]) >= need
            part = ((signed[lo:t + 1] == int(e[t])).any(0) & flick).float().cpu().numpy()
            a, b = max(0, t - hold), min(T, t + hold + 1)
            M[a:b] = np.maximum(M[a:b], part[None])
        return M

    lum = GF.luminance_cd(xt)
    M = flash_mask(GF.pixel_transitions(lum), f1)
    R = flash_mask(GF.red_transitions(xt)[0], f2)
    if pm["p1"] or pm["p2"] or hazard_any:                                    # 무늬 마스크: 패턴 위험이 없어도 이 조각에 위험이 있으면 만듦(12-02)
        Gm = GridPatternJudge(h, w, cpd_lo=MASK_MIN_CYCLES_PER_DEGREE)                         # 마스크 전용 — 굵은 무늬(0.15 cpd~)까지. 판정은 G(1–10 cpd) 그대로
        hz = None if hazard_frames is None else _dilate(np.asarray(hazard_frames, bool)[:T], max(1, int(round(0.5 * fps))))
        step = max(1, int(round(0.25 * fps))); last = None
        for t in range(T):
            if t % step == 0:
                b = Gm.frame(lum[t], maps=True, area_min=0.25)
                ma = b.get("mask_all")                                          # 확인을 통과한 모든 무늬 영역(12-02) — 가장 큰 한 영역만 쓰면 이어진 무늬가 빠짐
                last = ma if ma is not None and ma.any() else (b.get("mask") if b.get("is_pat") else None)
            if last is not None and (hz is None or hz[t]):                         # 위험 프레임(±0.5 초) 안에서만 — 무늬가 영상 내내 있으면 마스크가 계속 켜지는 문제(12-02)
                M[t] = np.maximum(M[t], last.astype(np.float32))
    del xt, lum; torch.cuda.empty_cache()
    kc = max(1, int(round(0.3 * ppd))) | 1; kd = max(1, int(round(0.15 * ppd))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)); kerd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    sig = 0.15 * ppd

    def post(A):
        if not A.any():
            return A
        out = np.empty_like(A)
        for t in range(T):
            if A[t].any():
                b = cv2.dilate(cv2.morphologyEx((A[t] > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, ker), kerd).astype(np.float32)
                out[t] = np.maximum(cv2.GaussianBlur(b, (0, 0), sig), (A[t] > 0.5).astype(np.float32))
            else:
                out[t] = A[t]
        n = max(1, int(round(0.2 * fps)))
        kern = np.r_[np.linspace(0, 1, n + 1), np.linspace(1, 0, n + 1)[1:]]
        lv = out.max((1, 2))
        env = np.clip(np.convolve(lv, kern, "same")[:T] / kern.max(), 0, 1)
        idx = np.arange(T)
        prev = np.maximum.accumulate(np.where(lv > 0, idx, -1))
        nxt = np.minimum.accumulate(np.where(lv > 0, idx, T)[::-1])[::-1]
        for t in np.flatnonzero(lv == 0):
            src = prev[t] if prev[t] >= 0 and (nxt[t] >= T or t - prev[t] <= nxt[t] - t) else (nxt[t] if nxt[t] < T else -1)
            if src >= 0 and env[t] > 0:
                out[t] = out[src] * env[t]
        return np.clip(out, 0, 1)
    return post(M), post(R)


def analyze(path, fps, hazard_labels, device, *, masks=False, on_chunk=None, ranges=None, total=None):
    """판정(+ 감광 마스크). 반환 {"labels": {label: bool[T]}, "v1_flashy": bool[T], "T", "size", "mask"(U, uint8 ½ 해상도), "red"}."""
    import cv2
    import numpy as np
    import torch
    import lumi_judge as J
    import lumi_judge.pipeline as JP
    from lumi_judge import grid_flash as GF
    from lumi_judge.grid_pattern import GridPatternJudge
    from lumi_judge.grid_motion import judge_pattern_motion
    from lumi_synth.measure import extended_flash
    JP.SKIP_PATTERN = True                                                      # B2 는 깜빡임·장면 전환만(패턴은 G)
    lab = {l: [] for l in LABELS}; flashy = []; U = []; RED = []; T = 0; size = None; starts = []; PIC = None; CUTS = []
    for a0, x in _read_chunks(path, fps, ranges):
        n, h, w = x.shape[:3]; size = (w, h); T += n; starts.append((a0, n))
        f1 = GF.judge_luminance(x, fps, device=device); f2 = GF.judge_red(x, fps, device=device)
        z = np.zeros(n, bool)
        cur = {l: z.copy() for l in LABELS}
        cur["휘도 플래시"] = f1["hazard_frames"] if f1["dangerous"] else z.copy()
        cur["적색 플래시"] = f2["hazard_frames"] if f2["dangerous"] else z.copy()
        cur["교집합"] = cur["휘도 플래시"] & cur["적색 플래시"]
        for f, name in ((f1, "휘도 연장"), (f2, "적색 연장")):
            if not f["dangerous"]:
                ex = extended_flash(f["transitions"], fps)
                if ex["extended_dangerous"]:
                    cur[name] = _dilate(ex["extended_frames"].astype(bool), int(round(5 * fps)))[:n]
        G = GridPatternJudge(h, w, cpd_lo=DETECTION_MIN_CYCLES_PER_DEGREE)
        k_t = max(1, int(fps // 30))                                            # 30 fps 넘는 영상은 패턴만 시간 솎음(깜빡임은 원래 fps)
        pm = judge_pattern_motion(x[::k_t], fps / k_t, G=G)
        if k_t > 1:
            for key in ("p1_frames", "p2_frames"):
                pm[key] = np.repeat(np.asarray(pm[key], bool), k_t)[:n]
        if pm["p1"]:
            p1f = np.asarray(pm["p1_frames"], bool)                              # G 규칙(1 초 창 안 0.5 초 이상)을 만족하는 창의 프레임만 구간으로
            win = max(1, int(math.ceil(fps - 1e-9))); need = int(math.ceil(0.5 * fps - 1e-9))
            cs = np.r_[0, np.cumsum(p1f)]; q = np.zeros(n, bool)
            for s0 in np.flatnonzero(cs[np.minimum(np.arange(n) + win, n)] - cs[:n] >= need):
                q[s0:s0 + win] |= p1f[s0:s0 + win]
            cur["정적 공간 패턴"] = q
        if pm["p2"]:
            cur["동적 공간 패턴"] = np.asarray(pm["p2_frames"], bool)
        r = J.analyze_frames(list(x), fps, device=device, mask_config=J.PartialMaskConfig(), collect_masks=masks)
        fm = {k: np.asarray(v, bool)[:n] for k, v in r.frame_masks.items()}
        cur["빠른 장면 전환"] = fm.get("빠른 장면 전환", z.copy())
        fl = z.copy()
        for l in V1_FLASHY:
            if l in hazard_labels and l in fm:
                fl |= fm[l]
        for l in LABELS:
            lab[l].append(cur[l])
        flashy.append(fl)
        if masks:
            hh, ww = max(1, h // 2), max(1, w // 2)
            V = np.zeros((n, hh, ww), np.uint8)
            if r.weight_masks_u8 is not None:
                for t in range(n):
                    V[t] = cv2.resize(np.asarray(r.weight_masks_u8[t]), (ww, hh), interpolation=cv2.INTER_AREA)
            hzf = fl.copy()
            for l in hazard_labels:
                hzf |= cur[l]
            M, Rm = _g2(x, fps, f1, f2, pm, G, hazard_any=bool(hzf.any()), hazard_frames=hzf)
            sc = cur["빠른 장면 전환"]
            H = np.stack([cv2.resize((M[t] * 255).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_AREA) for t in range(n)])
            H = np.maximum(H, np.where(sc[:, None, None], V, 0).astype(np.uint8))
            U.append(np.maximum(V, H))
            small = np.stack([cv2.resize(cv2.cvtColor(f_, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA) for f_ in x]).astype(np.float32)
            cut = np.r_[False, np.abs(np.diff(small, axis=0)).mean((1, 2)) > 35.0]   # 장면 컷(64×36 회색 평균 차 > 35)
            CUTS.append(cut)
            pic = cv2.resize((x.max(axis=(0, 3)) > 16).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST).astype(bool)
            PIC = pic if PIC is None else (PIC | pic)
            RED.append(np.stack([cv2.resize((Rm[t] * 255).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_AREA) for t in range(n)]))
            del M, Rm, H, V
        del r, x; torch.cuda.empty_cache()
        if on_chunk:
            on_chunk(T)
    if ranges is not None:                                                      # 범위 판정 → 전체 길이 배열로(범위 밖 = 감광으로 바뀌지 않은 프레임 = 원본 판정과 무관)
        N = int(total)
        full = {l: np.zeros(N, bool) for l in LABELS}; fl = np.zeros(N, bool)
        for (a0, n), *vals in zip(starts, *[lab[l] for l in LABELS], flashy):
            for l, v in zip(LABELS, vals[:-1]):
                full[l][a0:a0 + n] = v
            fl[a0:a0 + n] = vals[-1]
        return {"labels": full, "v1_flashy": fl, "T": N, "size": size, "checked_frames": T}
    out = {"labels": {l: np.concatenate(v) if v else np.zeros(0, bool) for l, v in lab.items()},
           "v1_flashy": np.concatenate(flashy) if flashy else np.zeros(0, bool), "T": T, "size": size}
    if masks:
        out["mask"] = np.concatenate(U); out["red"] = np.concatenate(RED); out["picture"] = PIC; out["cuts"] = np.concatenate(CUTS) if CUTS else np.zeros(T, bool)
    return out


def hold(M8, fps, sec=0.5):
    import numpy as np
    k = max(1, int(round(sec * fps))); T = len(M8); out = np.empty_like(M8)
    for t in range(T):
        out[t] = M8[max(0, t - k):min(T, t + k + 1)].max(0)
    return out


FULL_FRAME_COVERAGE = 60 / 100  # 구간 내 프레임별 위험 면적의 중앙값이 60% 이상이면 화면 전체를 감광한다.


def regularize(M8, R8, fps, picture, full_frac=None, need=None, cuts=None):
    """1.2.1 (12-01, 사용자 확인 후): 픽셀 마스크는 화면 대부분이 위험할 때 얼룩을 만들고, 일부만 어둡게 해 '면적'을 25 % 아래로
    떨어뜨려 통과하는(깜빡임은 남는) 문제가 있음 → 위험 구간(0.5 초 이내 간격은 합침)마다 마스크를 정리한다.
      · 구간 안 한 순간에 동시에 위험한 그림 비율(중앙값)이 60 % 이상 → 그 구간은 그림 영역 전체를 고르게(앞뒤 램프 유지)
      · 아니면 합집합을 닫고 구멍을 메운 한 덩어리를 구간 내내 같은 모양으로, 가장자리 0.4° 부드럽게
    세기 램프는 원래 마스크의 프레임별 최대값을 따름. 반환 (M8, R8, 구간 정보)."""
    import cv2
    import numpy as np
    from lumi_judge.grid_pattern import pixels_per_degree, VIEW_DEFAULT
    T, h, w = M8.shape
    pic = picture if picture is not None and picture.any() else np.ones((h, w), bool)
    ppd = float(pixels_per_degree(w * 2, h * 2, 0.0, VIEW_DEFAULT)) / 2           # 마스크는 분석 해상도의 ½
    k = max(3, int(round(1.0 * ppd)) | 1); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)); sig = 0.4 * ppd
    info = []

    def one(A, use_need=True):
        out = np.zeros_like(A)
        env = A.reshape(T, -1).max(1).astype(np.float32) / 255.0
        if use_need and need is not None:                                       # 판정기가 위험이라 한 프레임은 마스크가 비어도 구간에 포함(세기 1)
            nd = _dilate(need[:T], max(1, int(round(0.25 * fps))))
            env = np.where(nd, np.maximum(env, 1.0), env)
            A = A.copy(); A[nd & (A.reshape(T, -1).max(1) == 0)] = np.where(pic, 255, 0).astype(np.uint8)
        act = env > 0
        gap = max(1, int(round(0.5 * fps))); idx = np.flatnonzero(act)
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if 1 < b_ - a_ <= gap:
                act[a_:b_] = True
        d = np.diff(np.r_[0, act.astype(int), 0])
        for a0, a1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            env[a0:a1] = np.maximum(env[a0:a1], 0)
            un = (A[a0:a1] > 64).any(0)
            per = [(A[t] > 64)[pic].mean() for t in range(a0, a1) if A[t].any()]
            cov = float(np.median(per)) if per else 1.0                         # 한 순간에 동시에 위험한 그림 비율의 중앙값(합집합은 움직이면 커짐)
            if cov >= (FULL_FRAME_COVERAGE if full_frac is None else full_frac):
                shape = pic.astype(np.float32)
                mode = "전체"
            else:
                shape = None                                                    # 영역: 프레임마다 앞뒤 0.25 초 창(같은 장면 안)의 위험을 채운 모양(12-02 — 고정 모양은 움직이는 무늬·장면 전환을 못 따라감)
                mode = "영역"
            info.append({"start": round(a0 / fps, 2), "end": round(a1 / fps, 2), "coverage": round(cov, 3), "mode": mode})
            hw_ = max(1, int(round(0.25 * fps)))
            shot = np.cumsum(cuts[:T]) if cuts is not None else np.zeros(T, int)
            for t in range(a0, a1):
                if shape is not None:
                    sh = shape
                else:
                    lo_, hi_ = max(a0, t - hw_), min(a1, t + hw_ + 1)
                    ids = [u for u in range(lo_, hi_) if shot[u] == shot[t]]
                    m = (A[ids] > 64).any(0).astype(np.uint8)
                    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
                    hh_, ww_ = m.shape
                    ff = np.pad(m, 1); flood = np.zeros((hh_ + 4, ww_ + 4), np.uint8); cv2.floodFill(ff, flood, (0, 0), 1)
                    m = (m | (1 - ff[1:-1, 1:-1])).astype(np.float32)          # 구멍 메우기(테두리 여백 → 바깥은 메우지 않음)
                    sh = np.maximum(cv2.GaussianBlur(m, (0, 0), sig), m)
                out[t] = np.clip(sh * 255 * max(env[t], 1e-3 if env[t] > 0 else 0), 0, 255).astype(np.uint8)
            # 구간 안에서 원래 마스크가 0 인 프레임(사이 간격)은 앞뒤 세기로 이어 줌
            for t in range(a0, a1):
                if env[t] == 0:
                    out[t] = out[t - 1] if t > a0 else out[t]
        return out
    M = one(M8); R = one(R8, use_need=False) if R8.any() else R8
    return M, R, info


def segments(res, fps, hazard_labels, boundaries=None):
    import numpy as np
    out = []
    def frame_time(index):
        return boundaries[index] - boundaries[0] if boundaries is not None else index / fps
    for l in hazard_labels:
        m = res["labels"].get(l)
        if m is None or not m.any():
            continue
        gap = max(1, int(round(0.5 * fps)))                                      # 0.5 초 이내로 떨어진 구간은 하나로(건너뛰기 버튼이 잘게 쪼개지지 않게)
        m = m.copy(); idx = np.flatnonzero(m)
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if 1 < b_ - a_ <= gap:
                m[a_:b_] = True
        d = np.diff(np.r_[0, m.astype(int), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.append({"start": frame_time(a), "end": frame_time(b), "risk": l})
    fl = res.get("v1_flashy")
    if fl is not None and fl.any():                                             # 1.2.1: 팀원 판정기(B2)만 위험이라 한 구간도 표시(감광 이유가 보이게)
        cov = np.zeros(len(fl), bool)
        for l in hazard_labels:
            if res["labels"].get(l) is not None:
                cov |= res["labels"][l]
        only = fl & ~cov
        d = np.diff(np.r_[0, only.astype(int), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if frame_time(b) - frame_time(a) >= 0.2:
                out.append({"start": frame_time(a), "end": frame_time(b), "risk": "깜빡임 (팀원 판정기 B2)"})
    return sorted(out, key=lambda s: (s["start"], s["risk"]))


def passes(res, hazard_labels):
    return not any(res["labels"][l].any() for l in hazard_labels) and not res["v1_flashy"].any()


BLUR_SIGMAS_PX_AT_640 = (0.8, 1.2, 1.8)  # 640픽셀 폭 기준 가우시안 표준편차(픽셀)
SATURATED_RED_SHARE = 80 / 100
TARGET_RED_SHARE = 75 / 100  # 선형 RGB 합계에서 빨강이 차지하는 목표 비율


_BLUR_K = {}


def _gpu_blur(L, sigma):
    """(1.2.2) 선형광 [H,W,3] float32 가우시안 흐리기 — GPU(torch) 분리형 합성곱, 가장자리 반사. cv2.GaussianBlur 와 같은 식(반경 ≈ 4σ)."""
    import numpy as np
    import torch
    k = _BLUR_K.get(sigma)
    if k is None:
        r = max(1, int(round(4 * sigma)))
        x = torch.arange(-r, r + 1, dtype=torch.float32)
        g = torch.exp(-(x * x) / (2 * sigma * sigma)); g = (g / g.sum()).cuda()
        k = _BLUR_K[sigma] = (g.view(1, 1, 1, -1).repeat(3, 1, 1, 1), g.view(1, 1, -1, 1).repeat(3, 1, 1, 1), r)
    kx, ky, r = k
    t = torch.from_numpy(np.ascontiguousarray(L)).cuda().permute(2, 0, 1)[None]
    t = torch.nn.functional.conv2d(torch.nn.functional.pad(t, (r, r, 0, 0), mode="reflect"), kx, groups=3)
    t = torch.nn.functional.conv2d(torch.nn.functional.pad(t, (0, 0, r, r), mode="reflect"), ky, groups=3)
    return t[0].permute(1, 2, 0).cpu().numpy()


def render(source, target, fps, M8, R8, percent, encoder_factory, timing, on_frame=None, blur_frames=None, blur_sigma=0.0):
    """선형광에서 ① 적색 위험 영역의 **포화 빨강만** 밝기를 유지한 채 빨강 비율 0.75 까지 채도를 낮추고(1.2.1, 12-02)
    ② 감광 마스크 영역은 밝기를 곱해 낮춘다. 이전(1.2)의 '빨강 채널 추가 감광'은 빨강을 검붉게만 만들어 채도가 남았음.
    ③ (1.2.2) 패턴 위험 프레임(blur_frames[t])은 감광 전에 감광 마스크 영역을 선형광 가우시안(σ = blur_sigma × 폭/640 px)으로 흐린다.
       감광은 밝기를 곱해 줄여 줄무늬의 상대 대비(Michelson)가 그대로 남는다 — 흐리기는 줄무늬 자체를 지운다
       (합성 72 개: 상대 대비 0.55 → 0.11, 앞의 사람·사물은 거의 그대로 — 실험 기록 README 참고)."""
    import cv2
    import numpy as np
    from lumi_judge.mask_ops import upsample_weight_mask
    s = 1.0 - percent / 100.0
    v = np.arange(256, dtype=np.float32) / 255
    to_lin = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32)
    cap = cv2.VideoCapture(str(source))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        with encoder_factory(source, target, width, height, fps, timing, on_frame) as write_frame:
            for t in range(len(M8)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("감광 후보를 만들 때 원본 프레임을 읽을 수 없습니다.")
                if (percent or (blur_sigma > 0 and blur_frames is not None and t < len(blur_frames) and blur_frames[t])) and (M8[t].any() or R8[t].any()):
                    h, w = frame.shape[:2]
                    L = to_lin[frame]                                           # BGR 선형광
                    if R8[t].any():
                        wr = upsample_weight_mask(R8[t], target_width=w, target_height=h)
                        Y = 0.0722 * L[..., 0] + 0.7152 * L[..., 1] + 0.2126 * L[..., 2]
                        S = L.sum(-1); Rl = L[..., 2]; t_ = TARGET_RED_SHARE
                        den = (Rl - Y) - t_ * (S - 3 * Y)
                        k = np.where((Rl > (SATURATED_RED_SHARE - 1e-6) * S) & (np.abs(den) > 1e-9), (3 * t_ * Y - Y) / np.where(np.abs(den) > 1e-9, den, 1), 1.0)
                        k = np.clip(k, 0.0, 1.0)                                # 남길 채도 비율: 포화 빨강만 0.75 까지 — 나머지 픽셀은 1(그대로)
                        k = 1.0 - wr * (1.0 - k)
                        L = Y[..., None] + (L - Y[..., None]) * k[..., None]   # 밝기 유지
                    if M8[t].any():
                        wm = upsample_weight_mask(M8[t], target_width=w, target_height=h)
                        if blur_sigma > 0 and blur_frames is not None and t < len(blur_frames) and blur_frames[t]:
                            sg = blur_sigma * max(1.0, w / 640.0)                # 판정기는 화면 기준(cpd) — 해상도가 크면 줄무늬도 굵음
                            L = L * (1.0 - wm)[..., None] + _gpu_blur(L, sg) * wm[..., None]
                        L = L * (1.0 - wm * (1.0 - s))[..., None]
                    L = np.clip(L, 0, 1)
                    enc = np.where(L <= .0031308, L * 12.92, 1.055 * np.power(L, 1 / 2.4) - .055)
                    frame = np.rint(enc * 255).astype(np.uint8)
                write_frame(frame)
    finally:
        cap.release()


# Fitted on paired region/full verification timings (24 x 16 BGR channel means).
# A decoding mismatch or a different label selection uses the original region-first route.
REGION_FIRST_ABOVE_COLOR_CHANGE = 22.551500779710032


def prefer_region_first(path, expected_frames):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    previous = None
    summed_change = 0.0
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (24, 16), interpolation=cv2.INTER_AREA)
            means = small.mean(axis=(0, 1))
            if previous is not None:
                summed_change += np.abs(means - previous).sum()
            previous = means
            frames += 1
    except cv2.error:
        return True
    finally:
        cap.release()
    if frames != expected_frames or frames < 2:
        return True
    return summed_change / ((frames - 1) * 3) > REGION_FIRST_ABOVE_COLOR_CHANGE


def process_lumi12(source, destination, analysis_mode, hazard_types, *, report, deadline, helpers):
    """helpers = b2_video 의 probe·source_timing·candidate_encoder·AnalysisProgress (플레이어와 같은 인코딩·시간축)."""
    from tempfile import TemporaryDirectory
    from time import monotonic
    import shutil
    if analysis_mode not in {"detect", "verify"}:
        raise ValueError("지원하지 않는 루미 분석 모드입니다.")
    verify = analysis_mode == "verify"
    source, destination = Path(source), Path(destination)
    ffmpeg = shutil.which("ffmpeg") if verify else None
    if verify and not ffmpeg:
        raise ValueError("루미 1.2 보정 영상 인코딩에는 FFmpeg가 필요합니다.")
    progress = helpers["AnalysisProgress"](report)
    progress.update(0, "원본 영상 확인 중")
    frame_count, fps, boundaries = helpers["probe_timeline"](source, allow_short_lead=not verify)
    timing = helpers["source_timing"](source) if verify else None
    device = _device(os.getenv("LUMI_B2_DEVICE", "auto"))
    labels = LABELS
    scope = {}
    if hazard_types is not None:
        if not isinstance(hazard_types, (list, tuple)) or not hazard_types or not set(hazard_types).issubset(LABELS):
            raise ValueError("선택한 위험 유형을 이 루미 모델에서 검사할 수 없어요.")
        labels = tuple(dict.fromkeys(hazard_types)); scope["hazard_types"] = list(labels)
    tick = lambda a, b, stage: (lambda done: progress.update(a + (b - a) * min(done, frame_count) // max(1, frame_count), stage))
    orig = analyze(source, fps, labels, device, masks=verify, on_chunk=tick(2, 30 if verify else 94, "원본 검사 중"))
    if orig["T"] != frame_count:
        raise ValueError("루미 1.2 원본 분석의 프레임 수가 영상 정보와 다릅니다.")
    segs = segments(orig, fps, labels, boundaries)
    helpers["publish_original_intervals"](destination, segs)
    if not verify:
        progress.update(97, "원본 검사 결과 정리 중")
        return {"kind": "detection", "danger_segments": segs, "verified_strengths": [], **scope}
    import numpy as np
    flagged = any(orig["labels"][l].any() for l in labels) or orig["v1_flashy"].any()
    act = (orig["mask"].reshape(len(orig["mask"]), -1).max(1) > 0) | (orig["red"].reshape(len(orig["red"]), -1).max(1) > 0) | orig["v1_flashy"]
    for l in labels:
        act |= orig["labels"][l]
    act = _dilate(act, int(round(5 * fps)))                                     # 연장 깜빡임 5 초 창까지 여유
    d_ = np.diff(np.r_[0, act.astype(int), 0]); ranges = list(zip(np.flatnonzero(d_ == 1), np.flatnonzero(d_ == -1)))
    need = orig["v1_flashy"].copy()
    for l in labels:
        need |= orig["labels"][l]
    Mr, Rr, reg_info = regularize(orig["mask"], orig["red"], fps, orig.get("picture"), need=need, cuts=orig.get("cuts"))
    Mf, Rf, _ = regularize(orig["mask"], orig["red"], fps, orig.get("picture"), full_frac=0.0, need=need, cuts=orig.get("cuts"))
    families = [("구간 정리", Mr, Rr), ("구간 전체 화면", Mf, Rf)]               # 둘 다 실패하면 감광본 없음(위험 구간만 알림)
    pattern_frames = np.zeros(frame_count, dtype=bool)
    for label in ("정적 공간 패턴", "동적 공간 패턴"):
        if label in labels:
            pattern_frames |= orig["labels"][label][:frame_count]
    pattern_frames = _dilate(pattern_frames, int(round(PATTERN_BLUR_MARGIN_SECONDS * fps)))
    blur_sigmas = BLUR_SIGMAS_PX_AT_640 if pattern_frames.any() else (0.0,)
    has_mask = bool(Mr.any() or Rr.any())

    def enc(src, target, width, height, fps_, timing_, on_frame):
        return helpers["candidate_encoder"](src, target, width, height, fps_, ffmpeg, timing_, on_frame=on_frame)

    verified = []
    used_family = None
    used_pattern_blur = False
    with TemporaryDirectory(prefix="lumi12-", dir=destination.parent) as directory:
        work = Path(directory)
        tried = {}

        def test(fam, M8, R8, p, a, b, sigma=0.0):
            path = work / f"{fam}-{p}.mp4"
            render(source, path, fps, M8, R8, p, enc, timing,
                   on_frame=tick(a, (a + b) // 2, f"{fam} · 감광 {p}% 후보 생성 중"),
                   blur_frames=pattern_frames, blur_sigma=sigma)
            n_enc, fps_enc = helpers["probe"](path)
            if n_enc != frame_count or abs(fps_enc - fps) > .001:
                raise ValueError("루미 1.2 후보의 시간축이 원본과 일치하지 않습니다.")
            begin = (a + b) // 2
            limited = bool(p and ranges != [(0, frame_count)])
            if limited and (set(labels) != set(LABELS) or prefer_region_first(path, frame_count)):
                midpoint = (begin + b) // 2
                partial = analyze(path, fps, labels, device, ranges=ranges, total=frame_count,
                                  on_chunk=tick(begin, midpoint, f"감광 {p}% 위험 구간 재검사 중"))
                if not passes(partial, labels):
                    tried[(fam, p)] = (False, path)
                    path.unlink()
                    return False
                begin = midpoint
            chk = analyze(path, fps, labels, device,
                              on_chunk=tick(begin, b, f"감광 {p}% 후보 전체 재검사 중"))
            if chk["T"] != frame_count:
                raise ValueError("루미 1.2 재검사에서 일부 프레임을 확인하지 못했습니다.")
            ok = passes(chk, labels)
            if os.getenv("LUMI12_DEBUG"):
                left = {l: round(float(chk["labels"][l].sum()) / fps, 2) for l in labels if chk["labels"][l].any()}
                sys.stderr.write("LUMI12_TRY " + __import__("json").dumps({"family": fam, "percent": p, "G_left_sec": left,
                                 "B2_flash_left_sec": round(float(chk["v1_flashy"].sum()) / fps, 2)}, ensure_ascii=False) + chr(10))
            tried[(fam, p)] = (ok, path)
            if not ok:
                path.unlink(missing_ok=True)
            return ok

        if not flagged or not has_mask:
            # 위험이 없거나(0 % 후보 하나만 검사) 마스크가 비면 0 % 를 그대로 검증
            fam, M8, R8 = families[1]
            if test(fam, M8, R8, 0, 32, 96):
                verified.append((0, tried[(fam, 0)][1]))
        else:
            slot = 0
            candidates = [(name, mask, red, sigma) for name, mask, red in families for sigma in blur_sigmas]
            # Each family/blur setting tries its strongest value first. Only
            # the first passing setting proceeds to the binary search.
            max_trials = len(candidates) + math.ceil(math.log2(len(DIMMING_PERCENTAGES)))
            for name, M8, R8, sigma in candidates:
                fam = f"{name}·흐림{sigma}" if sigma else name
                if deadline - monotonic() < 60:
                    break
                lo, hi = 0, len(DIMMING_PERCENTAGES) - 1
                a = 32 + 60 * slot // max_trials; b = 32 + 60 * (slot + 1) // max_trials; slot += 1
                if not test(fam, M8, R8, DIMMING_PERCENTAGES[hi], a, b, sigma):
                    continue
                best = hi
                while lo < hi and deadline - monotonic() > 60:
                    mid = (lo + hi) // 2
                    a = 32 + 60 * slot // max_trials; b = 32 + 60 * (slot + 1) // max_trials; slot += 1
                    if test(fam, M8, R8, DIMMING_PERCENTAGES[mid], a, b, sigma):
                        best, hi = mid, mid
                    else:
                        lo = mid + 1
                verified = sorted((p, path) for (f, p), (ok, path) in tried.items() if f == fam and ok)
                used_family = fam
                used_pattern_blur = sigma > 0
                break
        progress.update(97, "검증 결과 저장 중")
        out = []
        for i, (p, path) in enumerate(verified):
            target = destination if i == 0 else destination.with_name(f"strength-{p}.mp4")
            path.replace(target)
            choice = {"reduction_percent": p, "output_path": str(target)}
            if used_pattern_blur:
                choice["corrections"] = ["pattern"]
            out.append(choice)
    result = {"danger_segments": segs, "verified_strengths": out, **scope}
    if os.getenv("LUMI12_DEBUG"):
        sys.stderr.write("LUMI12_REG " + __import__("json").dumps({"regions": reg_info, "family": used_family}, ensure_ascii=False) + chr(10))
    if out:
        return {"kind": "video", "output_path": str(destination), "processed_danger_segments": [], **result}
    return {"kind": "detection", **result}
