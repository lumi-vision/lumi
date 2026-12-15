"""8클래스 CNN 모델 정의와 전처리 (추론 전용 복사본).

출처: Google Drive `LUMI 공유 폴더/dl_8class_image_classifier.ipynb`
      (셀 4-2 ResNet18Truncated6, 셀 2 LetterboxResize·rgb_to_tensor, 셀 8 predict_single_image_8class)
학습 노트북의 정의를 그대로 옮겼다. 구조를 바꾸면 체크포인트를 로드할 수 없으므로 수정하지 않는다.
이 모듈은 torch가 설치된 검출 전용 Python(detector_python(), LUMI_DETECTOR_PYTHON → LUMI_B2_PYTHON)에서만 import한다.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18

CLASS_NAMES: tuple[str, ...] = (
    "안전", "휘도 플래시", "교집합", "빠른 장면 전환",
    "적색 플래시", "휘도 연장", "적색 연장", "정적 공간 패턴",
)
NUM_CLASSES = len(CLASS_NAMES)


class ResNet18Truncated6(nn.Module):
    """torchvision resnet18(weights=None)의 conv1 + layer1 + fc만 남긴 모델 (158,024 파라미터)."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.20) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.pool = backbone.avgpool
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)      # (B, 64, 96, 96) for 384 input
        x = self.layer1(x)    # (B, 64, 96, 96)  <- Grad-CAM 대상 층
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


MODEL_BUILDERS = {"resnet18_trunc6": ResNet18Truncated6}
GRADCAM_LAYER = {"resnet18_trunc6": "layer1"}


class LetterboxResize:
    """종횡비 유지 정사각형 변환. 축소 INTER_AREA, 확대 INTER_LINEAR, 회색(128) 패딩."""

    def __init__(self, size: int = 384, pad_value: int = 128) -> None:
        self.size = int(size)
        self.pad_value = int(pad_value)

    def __call__(self, rgb_u8: np.ndarray) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        if h == self.size and w == self.size:
            return rgb_u8
        scale = self.size / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb_u8, (new_w, new_h), interpolation=interp)
        pad_w, pad_h = self.size - new_w, self.size - new_h
        top, left = pad_h // 2, pad_w // 2
        return cv2.copyMakeBorder(
            resized, top, pad_h - top, left, pad_w - left,
            borderType=cv2.BORDER_CONSTANT, value=(self.pad_value,) * 3,
        )


def rgb_to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 RGB -> (3, H, W) float32 [0, 1]. 평균·표준편차 정규화는 하지 않는다."""
    chw = np.ascontiguousarray(rgb_u8.transpose(2, 0, 1))
    return torch.from_numpy(chw).to(dtype=torch.float32).mul_(1.0 / 255.0)


def bgr_frame_to_input(bgr_u8: np.ndarray, transform: LetterboxResize) -> torch.Tensor:
    """OpenCV로 읽은 BGR 프레임을 학습과 같은 입력 텐서 (3, 384, 384)로 변환한다."""
    return rgb_to_tensor(transform(cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)))


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, LetterboxResize, list[str]]:
    """체크포인트를 로드한다.

    학습 노트북은 torch.save로 dict(메타데이터 + model_state_dict)를 저장했다.
    weights_only=True로 먼저 시도하고, 실패하면 오류를 내며 멈춘다(신뢰하지 않는 pickle 실행 방지).
    팀 내부에서 받은 파일임을 확인한 경우에만 호출부에서 allow_unsafe 옵션을 따로 만든다.
    """
    # val_summary에 numpy 스칼라가 들어 있으면 weights_only 로드가 거부되므로, numpy 스칼라 타입만 허용 목록에 추가한다.
    numpy_safe = [np.dtype, np._core.multiarray.scalar, *{type(np.dtype(t)) for t in ("f8", "f4", "i8", "i4")}]
    with torch.serialization.safe_globals(numpy_safe):
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    name = str(ckpt["model_name"])
    if name not in MODEL_BUILDERS:
        raise ValueError(f"지원하지 않는 모델: {name}")
    model = MODEL_BUILDERS[name](num_classes=int(ckpt["num_classes"]), dropout=float(ckpt.get("dropout", 0.20)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    transform = LetterboxResize(int(ckpt.get("image_size", 384)), int(ckpt.get("pad_value", 128)))
    class_names = list(ckpt.get("class_names", CLASS_NAMES))
    if tuple(class_names) != CLASS_NAMES:
        raise ValueError(f"클래스 순서가 예상과 다릅니다: {class_names}")
    return model, transform, class_names
