"""Adapt the upstream B2 detector and its correction to browser-ready video."""

import json
import os
import shutil
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

if __package__:
    from .measurements import (
        MEASUREMENTS_FILE,
        export_measurements,
        intervals,
        risk_curve,
    )
    from .media_io import EncoderError, candidate_encoder, probe, probe_timeline, source_timing
else:
    from measurements import (
        MEASUREMENTS_FILE,
        export_measurements,
        intervals,
        risk_curve,
    )
    from media_io import EncoderError, candidate_encoder, probe, probe_timeline, source_timing
SOURCE = Path(__file__).resolve().parent / "lumi10"


STRENGTHS = range(0, 91, 10)


class AnalysisProgress:
    def __init__(self, report):
        self.report = report
        self.last = None

    def update(self, value, stage):
        current = (value, stage)
        if self.report is not None and current != self.last:
            self.report(value, stage)
            self.last = current

    def frames(self, total, start, end, stage):
        if self.report is None:
            return None
        self.update(start, stage)

        def frame_done(count):
            self.update(start + (end - start) * min(count, total) // total, stage)

        return frame_done


def dimming_schedule(has_masks, version, deadline):
    if not has_masks:
        yield 0
        return
    if version not in {"1.1", "r2"}:
        yield from STRENGTHS
        return

    longest = 0.0
    for index, strength in enumerate(STRENGTHS[:-1]):
        candidate_started = monotonic()
        yield strength
        now = monotonic()
        longest = max(longest, now - candidate_started)
        remaining = deadline - now
        outstanding = len(STRENGTHS) - index - 1
        # Masked candidates can take longer to recheck than the 0% candidate.
        if longest * (outstanding + 4) + 30 > remaining:
            if strength < 60 and longest * 6 + 30 < remaining:
                yield 60
            break
    yield STRENGTHS[-1]


def render_candidate(
    source, target, fps, analysis, percent, ffmpeg, *, timing, use_model_weights=False, on_frame=None
):
    """Apply the existing desktop app's inward-only, linear-light dimming rule."""
    import cv2
    import numpy as np

    width, height = analysis.orig_width, analysis.orig_height
    values = np.arange(256, dtype=np.float32) / 255
    linear = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    packed = analysis.packed_hazards.confirmed_core_packed
    cap = cv2.VideoCapture(str(source))
    try:
        with candidate_encoder(
            source, target, width, height, fps, ffmpeg, timing, on_frame=on_frame
        ) as write_frame:
            for index in range(analysis.total_frames):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("감광 후보를 만들 때 원본 프레임을 읽을 수 없습니다.")
                if percent:
                    small = np.unpackbits(packed[index], axis=-1)[..., : analysis.analysis_width]
                    if small.any():
                        mask = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
                        inside = mask.astype(bool)
                        if use_model_weights:
                            weights = analysis.get_frame_weight_mask(index, orig_resolution=True)[inside]
                        else:
                            distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                            weights = np.minimum(distance[inside] / 3, 1)
                        alpha = weights * (percent / 100)
                        corrected = linear[frame[inside]] * (1 - alpha[:, None])
                        encoded = np.where(
                            corrected <= 0.0031308, corrected * 12.92, 1.055 * corrected ** (1 / 2.4) - 0.055
                        )
                        frame[inside] = np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)
                write_frame(frame)
    finally:
        cap.release()


def recheck(path, analyze_video, options, frame_count, fps, *, on_frame=None):
    original_bounds = options.get("frame_boundaries")
    if original_bounds is not None:
        encoded_frames, encoded_fps, bounds = probe_timeline(path, allow_vfr=True)
        if (
            bounds is None
            or len(bounds) != len(original_bounds)
            or any(
                abs((a - original_bounds[0]) - (b - bounds[0])) > 0.000003
                for a, b in zip(original_bounds, bounds)
            )
        ):
            raise ValueError("보정본 프레임의 표시 시각이 원본과 다릅니다.")
        options = {**options, "frame_boundaries": bounds}
    else:
        encoded_frames, encoded_fps = probe(path)
    if encoded_frames != frame_count or abs(encoded_fps - fps) > 0.001:
        raise ValueError("B2 후보의 시간축이 원본과 일치하지 않습니다.")
    callbacks = {"on_frame": on_frame} if on_frame is not None else {}
    checked = analyze_video(path, **options, **callbacks, collect_physical_stats=False, collect_masks=False)
    if checked.total_frames != frame_count or abs(checked.fps - fps) > 0.001:
        raise ValueError("B2 후보 재검사에서 일부 프레임 또는 시간축을 확인하지 못했습니다.")
    return checked


def passes(checked, hazard_labels):
    return not (
        checked.is_dangerous
        or checked.intervals
        or any(checked.frame_masks[label].any() for label in hazard_labels)
    )


def try_adaptive(source, work, original, fps, ffmpeg, timing, profiles, check, is_verified, progress, deadline):
    """Try local contrast correction first. Never publish an unchecked encode."""
    import numpy as np

    if __package__:
        from .lumi_r2 import adaptive_dimming, encoding
    else:
        from lumi_r2 import adaptive_dimming, encoding

    count = original.total_frames
    clock = np.arange(count + 1) / fps if timing.boundaries is None else np.asarray(timing.boundaries)
    started = monotonic()
    stats = adaptive_dimming.measure(
        source, original, progress.frames(count, 21, 26, "구역별 밝기와 점멸 강도 측정 중"), clock
    )
    size = original.orig_width, original.orig_height
    gpu = encoding.use_nvenc(ffmpeg, *size, timing)
    for attempt in range(2):
        if attempt and deadline - monotonic() < 2 * (monotonic() - started) + 30:
            break
        first = 26 + attempt * 12
        target = work / "adaptive.mp4"
        while True:
            label = "GPU" if gpu else "CPU"
            renderer = progress.frames(count, first, first + 5, f"위험도별 자동 감광 중 · {label} 인코딩")
            codec = encoding.NVENC if gpu else encoding.cpu_options()
            try:
                with candidate_encoder(
                    source, target, *size, fps, ffmpeg, timing, on_frame=renderer, codec=codec
                ) as write:
                    adaptive_dimming.render(source, stats, clock, profiles, write, strong=bool(attempt))
                break
            except EncoderError:
                if not gpu:
                    raise
                # A driver failure can still occur after a successful probe.
                # Start the same correction from frame zero on the CPU.
                target.unlink(missing_ok=True)
                gpu = False
        checked = check(target, progress.frames(count, first + 5, first + 12, "자동 감광본 재검사 중"))
        if is_verified(checked):
            return target, list(profiles), risk_curve(checked, timing.video_delay)
        target.unlink()
    return None


def try_residual(
    source,
    base_path,
    work,
    count,
    fps,
    ffmpeg,
    check,
    is_verified,
    profiles,
    size,
    *,
    correction,
    timing,
    progress,
    start,
    end,
):
    current = base_path
    applied = {}
    for attempt in range(3):
        if not profiles:
            break
        target = work / f"{base_path.stem}-refine-{attempt}.mp4"
        first = start + (end - start) * attempt // 3
        last = start + (end - start) * (attempt + 1) // 3
        middle = (first + last) // 2
        renderer = progress.frames(count, first, middle, "추가 보정 중")
        with candidate_encoder(source, target, *size, fps, ffmpeg, timing, on_frame=renderer) as write_frame:
            correction.render_residual(
                current, count, fps, profiles, write_frame, strong=attempt > 0, boundaries=timing.boundaries
            )
        current.unlink()
        current = target
        applied.update(dict.fromkeys(profiles))
        checked = check(current, progress.frames(count, middle, last, "추가 보정본 재검사 중"))
        if is_verified(checked):
            return current, list(applied), risk_curve(checked, timing.video_delay)
        profiles = correction.correction_profiles(checked, fps, timing.boundaries)
    current.unlink(missing_ok=True)
    return None


def process_b2(source, destination, version="1.0", analysis_mode="verify", hazard_types=None, *, report=None):
    if analysis_mode not in {"detect", "verify"}:
        raise ValueError("지원하지 않는 루미 분석 모드입니다.")
    verify = analysis_mode == "verify"
    deadline = monotonic() + float(os.getenv("LUMI_JOB_TIMEOUT", "1800"))
    source, destination = Path(source), Path(destination)
    ffmpeg = shutil.which("ffmpeg") if verify else None
    if verify and not ffmpeg:
        raise ValueError("B2 보정 영상 인코딩에는 FFmpeg가 필요합니다.")
    progress = AnalysisProgress(report)
    progress.update(0, "원본 영상 확인 중")
    frame_count, fps, boundaries = probe_timeline(source, allow_vfr=version in {"1.1", "r2"})
    timing = replace(source_timing(source), boundaries=boundaries) if verify else None
    device = os.getenv("LUMI_B2_DEVICE", "auto")
    if version in {"1.1", "r2"}:
        if version == "r2":
            if __package__:
                from .lumi_r2 import lumi11_masks as detector
            else:
                from lumi_r2 import lumi11_masks as detector
        elif __package__:
            from .lumi11 import lumi11_masks as detector
        else:
            from lumi11 import lumi11_masks as detector
        engine_source = detector.ROOT
        analyze_video, options, hazard_labels = detector.load_engine(device)
    elif version == "1.0":
        engine_source = SOURCE
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        import torch
        from partial_coreops_1112 import B2PartialConfig
        from vdcoreps import ALL_HAZARD_LABELS, PSEConfig, ViewingConfig, analyze_video

        torch.set_num_threads(4)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in {"cuda", "cpu"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("B2에 지정된 연산 장치를 사용할 수 없습니다.")
        viewing = ViewingConfig(
            profile="laptop",
            diagonal_inch=15.6,
            viewing_distance_cm=56,
            l_max_cd_m2=200,
            analysis_max_width=640,
        )
        options = {
            "viewing": viewing,
            "pse": PSEConfig(),
            "mask_config": B2PartialConfig().to_mask_config(),
            "device": device,
        }
        hazard_labels = ALL_HAZARD_LABELS
    else:
        raise ValueError("지원하지 않는 루미 모델 버전입니다.")
    supported = tuple(hazard_labels)
    scope = {}
    if hazard_types is not None:
        if (
            not isinstance(hazard_types, (list, tuple))
            or not hazard_types
            or not set(hazard_types).issubset(hazard_labels)
        ):
            raise ValueError("선택한 위험 유형을 이 루미 모델에서 검사할 수 없어요.")
        hazard_labels = tuple(dict.fromkeys(hazard_types))
        options["hazard_types"] = hazard_labels
        scope["hazard_types"] = list(hazard_labels)
    on_frame = progress.frames(frame_count, 2, 18 if verify else 94, "원본 검사 중")
    # Reuse only per-video geometry, lookup tables and GPU kernels. The
    # pipeline resets the motion history whenever it starts a new pass.
    if version == "r2":
        options["detector_cache"] = {}
    callbacks = {"on_frame": on_frame} if on_frame is not None else {}
    if boundaries is not None:
        options["frame_boundaries"] = boundaries
    original = analyze_video(
        source, **options, **callbacks, collect_physical_stats=False, collect_masks=verify
    )
    if original.total_frames != frame_count or abs(original.fps - fps) > 0.001:
        raise ValueError("B2 원본 분석의 시간축을 확인할 수 없습니다.")

    offset = (timing or source_timing(source)).video_delay
    scope["risk_curve"] = risk_curve(original, offset)
    original_segments = intervals(original, boundaries)
    export_measurements(
        original,
        destination.parent / MEASUREMENTS_FILE,
        version,
        options,
        engine_source,
        supported,
        hazard_labels,
        boundaries,
    )
    if not verify:
        progress.update(97, "원본 검사 결과 정리 중")
        return {"kind": "detection", "danger_segments": original_segments, "verified_strengths": [], **scope}
    progress.update(20, "부분 보정 마스크 준비 중")
    if original.packed_hazards is None:
        raise ValueError("B2 원본 분석의 부분 마스크를 확인할 수 없습니다.")
    if version in {"1.1", "r2"}:
        detector.save_masks(original, destination.parent / ("r2-masks" if version == "r2" else "lumi11-masks"), source, options, png=False)

    def check(path, on_frame):
        if boundaries is not None:
            actual = source_timing(path)
            if abs(actual.video_delay - timing.video_delay) > 0.00001 or (
                (actual.audio_delay is None) != (timing.audio_delay is None)
            ):
                raise ValueError("보정본의 영상·오디오 시작 시각이 원본과 다릅니다.")
            if timing.audio_delay is not None:
                tolerance = 0.001 if timing.audio_codec == "copy" else 0.04
                if abs(actual.audio_delay - timing.audio_delay) > tolerance or (
                    timing.audio_duration is not None
                    and actual.audio_duration is not None
                    and abs(actual.audio_duration - timing.audio_duration) > tolerance
                ):
                    raise ValueError("보정본의 오디오 시간축이 원본과 다릅니다.")
        return recheck(path, analyze_video, options, frame_count, fps, on_frame=on_frame)

    def is_verified(checked):
        return passes(checked, hazard_labels)

    if version in {"r2", "1.1"}:
        if version == "r2":
            if __package__:
                from .lumi_r2 import residual_correction as correction
            else:
                from lumi_r2 import residual_correction as correction
        elif __package__:
            from .lumi11 import residual_correction as correction
        else:
            from lumi11 import residual_correction as correction
    candidates = {}
    pending = []
    strongest = None
    verified = []
    has_masks = original.packed_hazards.confirmed_core_packed.any()
    strengths = dimming_schedule(has_masks, version, deadline)
    candidate_slots = len(STRENGTHS) if has_masks else 1
    checked_candidates = 0
    longest_check = 0.0
    with TemporaryDirectory(prefix="candidates-", dir=destination.parent) as directory:
        work = Path(directory)
        sweep_start = 22
        if version == "1.1" and "공간 패턴" in hazard_labels and original.frame_masks["공간 패턴"].any():
            if __package__:
                from .lumi11.partial import correct
            else:
                from lumi11.partial import correct
            partial = correct(
                source, work, original, fps, timing, ffmpeg, candidate_encoder,
                check, is_verified, progress, options["device"], deadline,
            )
            if partial is not None:
                path, effects, checked = partial
                candidates[0] = (path, effects, risk_curve(checked, offset))
            strengths = ()
        if version == "r2" and has_masks and original.is_dangerous:
            profiles = correction.correction_profiles(original, fps, timing.boundaries)
            if profiles:
                adaptive = try_adaptive(
                    source, work, original, fps, ffmpeg, timing, profiles, check, is_verified, progress, deadline
                )
                if adaptive is not None:
                    # No fixed base dimming. The verified local corrections carry the effect.
                    candidates[0] = adaptive
                    strengths = ()
                else:
                    sweep_start = 50
        for strength in strengths:
            if strength == 0 and version == "1.1" and original.frame_masks["공간 패턴"].any():
                continue
            started = monotonic()
            path = work / f"strength-{strength}.mp4"
            slot = STRENGTHS.index(strength)
            first = sweep_start + (80 - sweep_start) * slot // candidate_slots
            last = sweep_start + (80 - sweep_start) * (slot + 1) // candidate_slots
            middle = (first + last) // 2
            renderer = progress.frames(frame_count, first, middle, f"감광 {strength}% 후보 생성 중")
            render_candidate(
                source,
                path,
                fps,
                original,
                strength,
                ffmpeg,
                timing=timing,
                use_model_weights=version in {"1.1", "r2"},
                on_frame=renderer,
            )
            checked = check(
                path, progress.frames(frame_count, middle, last, f"감광 {strength}% 후보 재검사 중")
            )
            checked_candidates += 1
            longest_check = max(longest_check, monotonic() - started)
            if is_verified(checked):
                candidates[strength] = (path, [], risk_curve(checked, offset))
            elif (
                version in {"1.1", "r2"}
                and not candidates
                and (profiles := correction.correction_profiles(checked, fps, timing.boundaries))
            ):
                # Keep the two bases with the lowest estimated intervention.
                cost = correction.correction_cost(profiles) + 0.25 * strength / 90
                size = (checked.orig_width, checked.orig_height)
                entry = (cost, strength, path, profiles, size)
                if strength == STRENGTHS[-1]:
                    strongest = entry
                pending.append(entry)
                pending.sort(key=lambda candidate: candidate[:2])
                if len(pending) > 2:
                    discarded = pending.pop()
                    if discarded is not strongest:
                        discarded[2].unlink()
            else:
                path.unlink()

        if strongest is not None and all(entry is not strongest for entry in pending):
            pending.append(strongest)

        if strongest is not None and checked_candidates < len(STRENGTHS):
            # Try a different residual profile early when the strength sweep had to shorten.
            pending.sort(key=lambda entry: entry is not strongest)

        for position, entry in enumerate(pending):
            if candidates and deadline - monotonic() < 3 * longest_check + 30:
                break
            _, strength, path, profiles, size = entry
            if entry is strongest and candidates and strength > min(candidates):
                used_effects = {effect for _, corrections, _ in candidates.values() for effect in corrections}
                if not used_effects or profiles.keys() <= used_effects:
                    continue
            first = 80 + 16 * position // len(pending)
            last = 80 + 16 * (position + 1) // len(pending)
            refined = try_residual(
                source,
                path,
                work,
                frame_count,
                fps,
                ffmpeg,
                check,
                is_verified,
                profiles,
                size,
                correction=correction,
                timing=timing,
                progress=progress,
                start=first,
                end=last,
            )
            if refined is not None:
                candidates[strength] = refined

        progress.update(97, "검증 결과 저장 중")
        for index, (strength, (path, corrections, curve)) in enumerate(sorted(candidates.items())):
            target = destination if index == 0 else destination.with_name(f"strength-{strength}.mp4")
            path.replace(target)
            choice = {"reduction_percent": strength, "output_path": str(target), "risk_curve": curve}
            if corrections:
                choice["corrections"] = corrections
            verified.append(choice)

    result = {"danger_segments": original_segments, "verified_strengths": verified, **scope}
    if verified:
        return {"kind": "video", "output_path": str(destination), "processed_danger_segments": [], **result}
    return {"kind": "detection", **result}


def report_progress(percent, stage):
    print(
        "LUMI_PROGRESS " + json.dumps({"percent": percent, "stage": stage}, ensure_ascii=False),
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    try:
        with redirect_stdout(sys.stderr):
            arguments = sys.argv[1:]
            if len(arguments) == 5:
                arguments[-1] = json.loads(arguments[-1])
            report = report_progress if os.getenv("LUMI_ANALYSIS_PROGRESS") == "1" else None
            payload = process_b2(*arguments, report=report)
        json.dump(payload, sys.stdout, ensure_ascii=False)
    except ValueError as exc:
        json.dump({"error": str(exc)}, sys.stdout, ensure_ascii=False)
        sys.exit(1)
