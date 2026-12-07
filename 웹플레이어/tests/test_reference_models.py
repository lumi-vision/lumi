import numpy as np
import pytest

pytest.importorskip("cv2", reason="모델 실행 환경의 OpenCV가 필요합니다.")

from colab.reference.apple import Apple, transfer
from colab.reference.kaya import Kaya


def test_apple_steady_and_flashing_full_frame():
    model = Apple(30)
    dark = np.full((20, 30, 3), 10, dtype=np.uint8)
    bright = np.full_like(dark, 240)
    for _ in range(60):
        score, params = model.frame(dark)
        assert score == 0 and params is None
    scores = []
    changes = []
    for i in range(90):
        frame = bright if i % 4 < 2 else dark
        score, params = model.frame(frame)
        scores.append(score)
        if params is not None:
            changes.append(transfer(*params)[240] < 240)
    assert max(scores) > 1 and any(changes)


def test_kaya_mixed_and_steady():
    detector = Kaya(30)
    dark = np.zeros((76, 102, 3), np.uint8)
    red = dark.copy()
    red[:, :, 2] = 255
    for _ in range(30):
        assert detector.frame(dark) == (0, 0)
    results = [detector.frame(red if i % 4 < 2 else dark) for i in range(60)]
    assert any(g > 3 and r > 3 for g, r in results)
