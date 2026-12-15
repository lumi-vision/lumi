"""Grad-CAM 히트맵 요약 (numpy·cv2만 사용).

cnn_worker(검출 전용 Python)가 호출하고, 메인 환경 테스트에서도 import한다.
히트맵 자체는 밖으로 내보내지 않고 원본 프레임 비율 좌표의 bbox와 집중도만 돌려준다.
- bbox: 최댓값의 region_threshold 배 이상인 픽셀 중 최댓값을 포함한 연결 영역의 경계 상자 [x, y, w, h] (0~1)
- concentration: 히트맵 전체 합 중 그 영역 안의 비율 (0~1, 클수록 한곳에 몰림)
"""

from __future__ import annotations

import cv2
import numpy as np


def letterbox_box(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    """models_8class.LetterboxResize와 같은 계산: 정사각 입력 안의 영상 영역 (left, top, w, h)."""
    if width == size and height == size:
        return 0, 0, size, size
    scale = size / float(max(width, height))
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    return (size - new_w) // 2, (size - new_h) // 2, new_w, new_h


def summarize_cam(cam: np.ndarray, *, frame_width: int, frame_height: int, input_size: int,
                  region_threshold: float) -> tuple[list[float], float]:
    heat = cv2.resize(np.maximum(cam.astype(np.float32), 0), (input_size, input_size),
                      interpolation=cv2.INTER_LINEAR)
    left, top, width, height = letterbox_box(frame_width, frame_height, input_size)
    content = np.maximum(heat[top:top + height, left:left + width], 0)
    peak = float(content.max()) if content.size else 0.0
    if not peak > 0:
        return [0.0, 0.0, 1.0, 1.0], 0.0
    mask = (content >= region_threshold * peak).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    peak_y, peak_x = np.unravel_index(int(content.argmax()), content.shape)
    region = labels == labels[peak_y, peak_x]
    ys, xs = np.nonzero(region)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    bbox = [round(x0 / width, 4), round(y0 / height, 4), round((x1 - x0) / width, 4), round((y1 - y0) / height, 4)]
    concentration = float(content[region].sum() / content.sum())
    return bbox, round(min(1.0, concentration), 4)
