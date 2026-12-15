"""8클래스 CNN 워커. 검출 전용 Python(detector_python(): LUMI_DETECTOR_PYTHON, 비우면 루미 엔진 환경 LUMI_B2_PYTHON)에서 ``-m``으로 실행한다.

모드
- probs(기본): sample_fps 격자 시각의 프레임 → 학습과 같은 전처리(models_8class) → 8개 클래스 softmax 확률.
  구간 집계는 메인 환경의 cnn_adapter가 pipeline.yaml 값으로 한다.
- gradcam: 지정한 키프레임 시각마다 대상 클래스의 Grad-CAM을 계산해 bbox·집중도 요약만 출력한다
  (특징 맵·히트맵은 내보내지 않는다).
결과는 JSON 한 줄로 stdout에 출력한다. 원본 영상은 읽기만 한다. 오류는 stderr 마지막 줄에 남기고 종료 코드 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

WORKER = "lumi-cnn-8class-v1"


def load_model(args: argparse.Namespace):
    from core.explanation.detectors.models_8class import MODEL_BUILDERS, load_checkpoint

    weights = Path(args.weights)
    version = hashlib.sha256(weights.read_bytes()).hexdigest()[:12]
    model, transform, class_names = load_checkpoint(weights, args.device)
    if type(model) is not MODEL_BUILDERS.get(args.model):
        raise ValueError(f"체크포인트 모델이 설정({args.model})과 다릅니다.")
    if (transform.size, transform.pad_value) != (args.image_size, args.pad):
        raise ValueError(f"체크포인트 전처리({transform.size}, {transform.pad_value})가 "
                         f"설정({args.image_size}, {args.pad})과 다릅니다.")
    return model, transform, class_names, {"name": args.model, "version": version}


def open_video(path: str):
    import cv2

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError("영상을 열 수 없습니다.")
    return capture


def run_probs(args: argparse.Namespace) -> dict:
    import cv2
    import torch

    from core.explanation.detectors.models_8class import bgr_frame_to_input

    model, transform, class_names, model_info = load_model(args)
    capture = open_video(args.video)
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    step_ms = 1000.0 / args.sample_fps
    times: list[int] = []
    probs: list[list[float]] = []
    batch, batch_times = [], []

    def flush() -> None:
        with torch.inference_mode():
            logits = model(torch.stack(batch).to(args.device))
            probs.extend(logits.softmax(dim=1).cpu().tolist())
        times.extend(batch_times)
        batch.clear()
        batch_times.clear()

    next_ms, index, last_ms = 0.0, -1, None
    try:
        while capture.grab():
            index += 1
            ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if ms <= 0 and index > 0 and source_fps > 0:   # 시각을 주지 않는 컨테이너
                ms = index * 1000.0 / source_fps
            if last_ms is not None and ms <= last_ms:       # 역행·중복 시각은 건너뛴다
                continue
            last_ms = ms
            if ms + 1e-6 < next_ms:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            batch.append(bgr_frame_to_input(frame, transform))
            batch_times.append(int(round(ms)))
            while next_ms <= ms + 1e-6:
                next_ms += step_ms
            if len(batch) >= args.batch_size:
                flush()
        if batch:
            flush()
    finally:
        capture.release()
    if not times:
        raise ValueError("영상 프레임을 읽을 수 없습니다.")
    frame_ms = 1000.0 / source_fps if source_fps > 0 else step_ms
    return {
        "worker": WORKER, "mode": "probs", "model": model_info, "class_names": class_names,
        "sample_fps": args.sample_fps, "source_fps": source_fps,
        "duration_ms": int(round(last_ms + frame_ms)), "device": args.device,
        "times_ms": times, "probs": [[round(p, 6) for p in row] for row in probs],
    }


def frames_at(capture, targets_ms: list[int]) -> dict[int, tuple[float, object]]:
    """각 목표 시각에 처음 도달한(반 프레임 이내) 프레임을 고른다. 반환: {목표 ms: (실제 ms, BGR)}."""
    import cv2

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    half_ms = 500.0 / source_fps if source_fps > 0 else 0.0
    targets = sorted(set(targets_ms))
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0, targets[0] - 1000))
    found: dict[int, tuple[float, object]] = {}
    position = 0
    while position < len(targets) and capture.grab():
        ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        if ms + half_ms < targets[position]:
            continue
        ok, frame = capture.retrieve()
        while position < len(targets) and ms + half_ms >= targets[position]:
            if ok:
                found[targets[position]] = (ms, frame)
            position += 1
    missing = [t for t in targets if t not in found]
    if missing:
        raise ValueError(f"키프레임을 읽지 못했습니다: {missing}")
    return found


def gradcam_maps(model, inputs, class_index: int, layer_name: str):
    """대상 클래스 logit에 대한 Grad-CAM. 반환: (B, h, w) 히트맵, 대상 클래스 softmax 확률."""
    import torch

    layer = getattr(model, layer_name, None)
    if layer is None:
        raise ValueError(f"Grad-CAM 층을 찾을 수 없습니다: {layer_name}")
    store = {}

    def hook(_module, _inputs, output):
        store["activation"] = output
        output.register_hook(lambda grad: store.__setitem__("gradient", grad))

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(inputs)
            model.zero_grad(set_to_none=True)
            logits[:, class_index].sum().backward()
    finally:
        handle.remove()
    activation, gradient = store["activation"].detach(), store["gradient"].detach()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1))
    return cam.cpu().numpy(), logits.detach().softmax(dim=1)[:, class_index].cpu().tolist()


def run_gradcam(args: argparse.Namespace) -> dict:
    import torch

    from core.explanation.detectors.models_8class import bgr_frame_to_input
    from core.explanation.tools.cam import summarize_cam

    model, transform, class_names, model_info = load_model(args)
    if not 0 <= args.target_index < len(class_names):
        raise ValueError("Grad-CAM 대상 클래스 번호가 범위를 벗어났습니다.")
    targets = [int(value) for value in args.keyframes_ms.split(",") if value.strip()]
    if not targets:
        raise ValueError("Grad-CAM을 계산할 키프레임이 없습니다.")
    capture = open_video(args.video)
    try:
        frames = frames_at(capture, targets)
    finally:
        capture.release()
    ordered = sorted(frames)
    inputs = torch.stack([bgr_frame_to_input(frames[t][1], transform) for t in ordered]).to(args.device)
    cams, target_probs = gradcam_maps(model, inputs, args.target_index, args.gradcam_layer)
    regions = []
    for target, cam, prob in zip(ordered, cams, target_probs):
        frame = frames[target][1]
        bbox, concentration = summarize_cam(cam, frame_width=frame.shape[1], frame_height=frame.shape[0],
                                            input_size=transform.size, region_threshold=args.region_threshold)
        regions.append({"ms": target, "frame_ms": round(frames[target][0], 3), "bbox": bbox,
                        "concentration": concentration, "target_prob": round(prob, 6)})
    return {"worker": WORKER, "mode": "gradcam", "model": model_info, "class_index": args.target_index,
            "layer": args.gradcam_layer, "device": args.device, "gradcam": regions}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("probs", "gradcam"), default="probs")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image-size", type=int, required=True)
    parser.add_argument("--pad", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-fps", type=float)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--keyframes-ms", default="")
    parser.add_argument("--target-index", type=int, default=-1)
    parser.add_argument("--gradcam-layer", default="")
    parser.add_argument("--region-threshold", type=float, default=0.0)
    args = parser.parse_args()
    try:
        import torch

        torch.set_num_threads(4)
        if args.mode == "probs":
            if not args.sample_fps or args.sample_fps <= 0:
                raise ValueError("--sample-fps가 필요합니다.")
            payload = run_probs(args)
        else:
            if not 0 < args.region_threshold <= 1:
                raise ValueError("--region-threshold는 0보다 크고 1 이하여야 합니다.")
            payload = run_gradcam(args)
    except Exception as exc:  # 워커 경계: 원인만 한 줄로 남긴다
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
