"""Export masks produced by the supplied LUMI 1.1 detector."""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "vdcoreps"
if not SOURCE.is_dir():
    SOURCE = ROOT / "vdcoreps-20261129T094633Z-1-001" / "vdcoreps"


def load_engine(device="auto"):
    """The engine owns the thresholds, STFT logic and mask generation."""
    if not SOURCE.is_dir():
        raise ValueError("루미 1.1 기준 소스 폴더가 없습니다.")
    legacy = sys.modules.get("vdcoreps")
    if legacy is not None and Path(legacy.__file__).resolve().parent != SOURCE.resolve():
        raise RuntimeError("루미 1.1은 다른 버전과 별도 프로세스에서 실행해야 합니다.")
    if str(SOURCE.parent) not in sys.path:
        sys.path.insert(0, str(SOURCE.parent))
    import torch
    from vdcoreps import ALL_HAZARD_LABELS, PartialMaskConfig, PSEConfig, ViewingConfig, analyze_video

    torch.set_num_threads(4)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("지정한 루미 1.1 연산 장치를 사용할 수 없습니다.")
    options = {
        "viewing": ViewingConfig(profile="laptop", l_max_cd_m2=200.0),
        "pse": PSEConfig(),
        "mask_config": PartialMaskConfig(
            temporal_window_sec=0.16, temporal_fade_sec=0.20, pattern_contrast_criterion="itur",
        ),
        "device": device,
    }
    return analyze_video, options, ALL_HAZARD_LABELS


def save_masks(result, folder, source, options, *, png=True):
    import cv2
    import numpy as np

    packed = result.packed_hazards
    if packed is None or result.weight_masks_u8 is None:
        raise RuntimeError("루미 1.1 분석 결과에 부분 마스크가 없습니다.")
    if len(packed.confirmed_core_packed) != result.total_frames or len(result.weight_masks_u8) != result.total_frames:
        raise RuntimeError("루미 1.1 마스크 프레임 수가 입력과 다릅니다.")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    arrays = {
        "core_packed": packed.confirmed_core_packed,
        "soft_u8": result.weight_masks_u8,
        "analysis_width": np.array(result.analysis_width),
        "fps": np.array(result.fps),
        "original_hw": np.array([result.orig_height, result.orig_width]),
    }
    if packed.red_confirmed_core_packed is not None:
        arrays["red_core_packed"] = packed.red_confirmed_core_packed
    if options.get("frame_boundaries") is not None:
        arrays["frame_boundaries_sec"] = np.asarray(options["frame_boundaries"], dtype=np.float64)
    np.savez_compressed(folder / "masks.npz", **arrays)
    result.intervals_df.to_csv(folder / "intervals.csv", index=False, encoding="utf-8-sig")
    if png:
        binary_masks = {"core": packed.confirmed_core_packed}
        if packed.red_confirmed_core_packed is not None:
            binary_masks["red_core"] = packed.red_confirmed_core_packed
        for name in (*binary_masks, "soft"):
            (folder / name).mkdir()
        size = (result.orig_width, result.orig_height)

        def write_png(name, index, image):
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError(f"{name} 마스크 {index}번 프레임을 저장하지 못했습니다.")
            (folder / name / f"{index:06d}.png").write_bytes(encoded.tobytes())

        for index in range(result.total_frames):
            for name, data in binary_masks.items():
                mask = np.unpackbits(data[index], axis=-1)[..., :result.analysis_width] * 255
                write_png(name, index, cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))
            soft = np.rint(result.get_frame_weight_mask(index, orig_resolution=True) * 255).astype(np.uint8)
            write_png("soft", index, soft)

    active = packed.confirmed_core_packed.any(axis=(1, 2))
    report = {
        "model": "루미 1.1", "source": Path(source).name,
        "frames": result.total_frames, "fps": result.fps,
        "original_size": [result.orig_width, result.orig_height],
        "analysis_size": [result.analysis_width, result.analysis_height],
        "device": str(result.device), "intervals": len(result.intervals),
        "detected_types": list(result.active_labels),
        "mask_frames": int(active.sum()), "png_exported": png,
        "settings": {key: asdict(options[key]) for key in ("viewing", "pse", "mask_config")},
        "source_sha256": {item.relative_to(SOURCE).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
                           for item in sorted(SOURCE.rglob("*.py"))},
    }
    if "hazard_types" in options:
        report["hazard_types"] = list(options["hazard_types"])
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="루미 1.1 프레임별 마스크 생성")
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, help="새 결과 폴더 경로")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    if args.video is None:
        from tkinter import Tk, filedialog
        window = Tk()
        try:
            window.withdraw()
            chosen = filedialog.askopenfilename(title="루미 1.1 분석 영상 선택")
        finally:
            window.destroy()
        if not chosen:
            return 0
        args.video = Path(chosen)
    result_dir = args.output or ROOT / "results" / (
        args.video.stem + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    analyze, options, _ = load_engine(args.device)
    result = analyze(args.video.resolve(strict=True), **options, collect_physical_stats=True, collect_masks=True)
    report = save_masks(result, result_dir, args.video, options)
    print(f"처리 완료 · {report['frames']}프레임 · 핵심 마스크 {report['mask_frames']}프레임")
    print(result_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
