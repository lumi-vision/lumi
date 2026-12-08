import pytest

pytest.importorskip("cv2")
pytest.importorskip("pandas")
import numpy as np
from colab.lumi11.residual_correction import temporal_frames

def test_temporal_flashes_preserve_moving_edges():
    frames = []
    for i in range(18):
        frame = np.full((24, 36, 3), 240 if i % 2 else 70, dtype=np.uint8)
        frame[:, i:i + 5] = 0
        frames.append(frame)

    class Capture:
        def __init__(self):
            self.frames = iter(frames)

        def read(self):
            return True, next(self.frames)

    for bounds in (None, np.cumsum([0.] + [.03, .05] * 9)):
        corrected = list(temporal_frames(Capture(), Capture(), len(frames), np.ones(len(frames)),
                                         25, 36, 24, False, bounds))
        assert np.all(corrected[9][:, 9:14] == 0), "neighbouring frames filled the moving black stripe"
        assert 0 < corrected[9][0, 0, 0] < frames[9][0, 0, 0]
        assert np.all(corrected[9][:, :9] == corrected[9][0, 0])
