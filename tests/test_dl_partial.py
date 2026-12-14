"""Tests for the optional DL engine. Run in the engine environment."""
from contextlib import contextmanager
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase, SkipTest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

try:
    import cv2
    import numpy as np
    import torch
except ImportError as exc:
    raise SkipTest("requires the DL environment") from exc

from models.lumi11 import partial
from models.lumi11.partial.natural import dim, pattern_alpha, tone, recover_texture


def record(pattern, flash):
    return SimpleNamespace(total_frames=len(pattern), orig_width=160, orig_height=90,
                           frame_masks={"공간 패턴": np.array(pattern, bool),
                                        "휘도 플래시": np.array(flash, bool)})


class PartialCorrectionTests(TestCase):
    def test_weights_on_cpu(self):
        src = np.full((90, 160, 3), 58, np.uint8)
        prob = partial.StudentSegmenter(device="cpu").predict([src])[0]
        self.assertEqual(prob.shape, src.shape[:2])
        self.assertTrue(np.isfinite(prob).all())

    def test_pattern_and_temporal_footprints(self):
        src = np.random.default_rng(7).integers(0, 256, (90, 160, 3), dtype=np.uint8)
        mask = np.zeros(src.shape[:2], bool)
        mask[15:55, 20:85] = True
        dst = dim(src, mask.astype(np.float32), .65)
        np.testing.assert_array_equal(src[~mask], dst[~mask])
        self.assertTrue((src[mask] != dst[mask]).any())
        cells = np.zeros(mask.shape, np.float32)
        cells[:, 100:] = 1.
        toned = tone(dst, cells, 0.)
        np.testing.assert_array_equal(toned[:, :100], dst[:, :100])
        self.assertTrue((toned[:, 100:] != dst[:, 100:]).any())

    def test_protect_obscuring_foreground(self):
        frame = np.zeros((252, 448, 3), np.uint8)
        for i in range(0,448,10):
            frame[:, i:i+5] = 250
        frame[:, :160] = 220
        mask = recover_texture(frame, np.ones(frame.shape[:2], np.float32))
        self.assertFalse(mask[100, 50])
        self.assertTrue(mask[100, 300])

    def test_rechecks_accumulate_and_do_not_modify_original(self):
        first = record([1,0,0], [0,0,1])
        plan = partial.Plan(first, 24.)
        left = record([0,1,0], [0,1,0])
        plan.incorporate(left)
        self.assertFalse(plan.repeats.any())
        plan.incorporate(left)
        np.testing.assert_array_equal(plan.flags, [True,True,False])
        np.testing.assert_array_equal(plan.repeats, [0,1,0])
        np.testing.assert_array_equal(first.frame_masks["공간 패턴"], [True,False,False])

    def test_never_publish_a_failed_encode(self):
        @contextmanager
        def encoder(source, target, *args, **kwargs):
            target.write_bytes(b"candidate")
            yield lambda _: None

        original = record([1,0], [0,0])
        with TemporaryDirectory() as wd, patch.object(partial, "StudentSegmenter"), \
                patch.object(partial, "PersonMasks"), patch.object(partial, "render"):
            result = partial.correct(None, Path(wd), original, 24, None, None, encoder,
                                     lambda *_: original, lambda _: False,
                                     SimpleNamespace(frames=lambda *_: None),
                                     "cpu", monotonic()+300)
            self.assertIsNone(result)
            self.assertEqual(list(Path(wd).iterdir()), [])

    def test_dimming_preserves_detail_and_hue(self):
        src = np.zeros((5, 8, 3), np.uint8)
        src[2, 2] = [80, 160, 240]
        mask = np.ones(src.shape[:2], np.float32)
        for highlights in (True, False):
            dst = dim(src, mask, .80, highlights=highlights)
            self.assertTrue(np.all(dst <= src))
            self.assertTrue(0 < dst[2, 2, 2] < 240)
            changed = 255 - src
            changed[2, 2] = src[2, 2]
            np.testing.assert_array_equal(
                dst[2, 2], dim(changed, mask, .80, highlights=highlights)[2, 2])
            self.assertLess(abs(3*int(dst[2, 2, 0])-int(dst[2, 2, 2])), 3)

    def test_person_protection_also_applies_to_recovered_stripes(self):
        p = np.zeros((40, 60), np.float32)
        protected = np.zeros(p.shape, np.uint8)
        protected[:, 10:30] = 255
        alpha = pattern_alpha(p, p > .5, protected, np.ones_like(p))
        self.assertFalse(alpha[:, 10:30].any())
        self.assertTrue(alpha[:, 30:].all())
