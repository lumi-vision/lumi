"""Frame-level LUMI spatial-pattern classifier, shared by detection and verification."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .config import PSEConfig


class PatternRegNet(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from torchvision.models import regnet_y_1_6gf

        if (checkpoint["backbone"], checkpoint["pool_mode"]) != ("regnet_y_1_6gf_b2_trunc", "gap_gmp"):
            raise ValueError("지원하지 않는 공간 패턴 모델 구조입니다.")
        backbone = regnet_y_1_6gf(weights=None)
        self.stem = backbone.stem
        self.block1 = backbone.trunk_output.block1
        blocks = list(backbone.trunk_output.block2.children())
        split = len(blocks) - checkpoint["unfreeze_b2_last_n"]
        self.block2_frozen = nn.Sequential(*blocks[:split])
        self.block2_tail = nn.Sequential(*blocks[split:])
        self.head = nn.Sequential(nn.Dropout(checkpoint["config"]["dropout"]), nn.Linear(240, 1))
        self.load_state_dict(checkpoint["model_state_dict"], strict=True)

    def forward(self, inputs):
        features = self.block2_tail(self.block2_frozen(self.block1(self.stem(inputs))))
        pooled = torch.cat((features.mean((2, 3)), features.amax((2, 3))), dim=1)
        return self.head(pooled).flatten().sigmoid()


class PatternClassifier:
    def __init__(self, device):
        path = Path(__file__).resolve().parents[1] / "pattern_regnet.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = PatternRegNet(checkpoint).eval().to(device)
        config = checkpoint["config"]
        self.width, self.height = config["target_width"], config["target_height"]
        self.rotate_portrait = config["auto_rotate_portrait_90"]
        self.padding = config["pad_value"]

        self.threshold = float(checkpoint["threshold"])
        if self.threshold != PSEConfig().pattern_score_min:
            raise ValueError("공간 패턴 가중치와 판정 기준의 버전이 일치하지 않습니다.")
        self.device = device
        self.mean = torch.tensor(config["imagenet_mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(config["imagenet_std"], device=device).view(1, 3, 1, 1)

    def prepare(self, frame):
        if self.rotate_portrait and frame.shape[0] > frame.shape[1]:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        h, w = frame.shape[:2]
        scale = min(self.width / w, self.height / h)
        size = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = np.full((self.height, self.width, 3), self.padding, dtype=np.uint8)
        x, y = (self.width - size[0]) // 2, (self.height - size[1]) // 2
        rgb[y:y + size[1], x:x + size[0]] = resized[:, :, ::-1]
        return rgb

    @torch.inference_mode()
    def scores(self, prepared):
        batch = torch.from_numpy(np.stack(prepared)).to(self.device).permute(0, 3, 1, 2)
        inputs = (batch.float().div_(255) - self.mean) / self.std
        return self.model(inputs).cpu().tolist()


@lru_cache(maxsize=1)
def load_pattern_classifier(device):
    return PatternClassifier(device)
