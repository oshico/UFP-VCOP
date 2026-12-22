"""Checks of our implementations against the worked examples of the slides and against OpenCV."""
import cv2
import numpy as np

from vcop.classic.descriptors import (SHAPE_NAMES, hog, lbp_image, orientation_votes,
                                      shape_descriptors, temporal_spectrum)
from vcop.classic.features import clip_features
from vcop.classic.segmentation import fill_holes, otsu_threshold, segment
from vcop.degrade import background_only, conditions, median_filter, salt_pepper

CFG = {"segmentation": "median", "min_threshold": 15, "hog_size": 64}
RNG = np.random.default_rng(0)


def moving_square(t=16, size=224):
    clip = np.full((t, size, size, 3), 90, np.uint8)
    for i in range(t):
        clip[i, 80:140, 10 + 10 * i:50 + 10 * i] = (220, 60, 60)
    return clip


def test_lbp_slide_example():                              # M6 s.50: 0x2E = 46
    assert lbp_image(np.uint8([[90, 50, 20], [40, 30, 15], [20, 80, 10]]))[1, 1] == 0x2E


def test_hog_vote_slide_example():                         # M6 s.53: 88 at 105 deg -> 66 and 22
    v = orientation_votes(np.array([88.0]), np.array([105.0]))[0]
    assert np.allclose(v, [0, 0, 0, 0, 0, 66, 22, 0, 0])
    v = orientation_votes(np.array([10.0]), np.array([170.0]))[0]    # wraps from 160 to 0
    assert np.allclose(v[[8, 0]], [5, 5])


def test_hog_length_slide():                               # M6 s.51: 64x128 patch -> 3780
    assert hog(RNG.integers(0, 256, (128, 64, 3), dtype=np.uint8)).size == 3780


def test_otsu_equals_opencv():
    for _ in range(20):
        a, b = RNG.normal(RNG.integers(30, 100), 12, 4000), RNG.normal(RNG.integers(120, 230), 15, 3000)
        img = np.clip(np.concatenate([a, b]), 0, 255).astype(np.uint8).reshape(70, 100)
        assert otsu_threshold(img) == cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0]
    assert otsu_threshold(np.zeros((8, 8), np.uint8)) == 255


def test_fill_holes_and_euler():
    ring = np.zeros((40, 40), np.uint8)
    cv2.circle(ring, (20, 20), 12, 1, 4)
    euler = SHAPE_NAMES.index("euler")
    assert shape_descriptors(ring)[euler] == 0             # M6 s.26: one component, one hole
    assert shape_descriptors(fill_holes(ring))[euler] == 1
    assert fill_holes(ring)[20, 20] == 1 and fill_holes(ring)[0, 0] == 0


def test_hu_invariant_and_orientation():
    a = np.zeros((200, 200), np.uint8)
    cv2.rectangle(a, (40, 60), (120, 90), 1, -1)
    b = np.roll(cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE), 15, 0)
    da, db = shape_descriptors(a), shape_descriptors(b)
    hu = [SHAPE_NAMES.index(f"hu{i}") for i in (1, 2)]
    assert np.allclose(da[hu], db[hu], atol=1e-6)
    c = SHAPE_NAMES.index("cos2a")
    assert np.isclose(da[c], 1) and np.isclose(db[c], -1)  # horizontal vs. vertical axis


def test_segmentation_finds_the_moving_square():
    clip = moving_square()
    for method in ("median", "frame_diff", "average"):
        assert segment(clip, {**CFG, "segmentation": method}).any()
    truth = (clip[..., 0] == 220).astype(np.uint8)
    masks = segment(clip, CFG)
    iou = (masks & truth).sum() / (masks | truth).sum()    # Jaccard index, M7 s.20
    assert iou > 0.85
    assert not segment(np.full_like(clip, 90), CFG).any()  # static clip -> empty mask


def test_spectrum_finds_the_repetition_rate():
    s = np.sin(2 * np.pi * 3 * np.arange(16) / 16) + 5
    assert temporal_spectrum(s).argmax() == 2              # 3 cycles per clip = bin 3 (DC removed)


def test_features_and_degradations():
    clip = moving_square()
    f = clip_features(clip, CFG)
    assert all(np.isfinite(v).all() for v in f.values())
    for name, _, _, fn in conditions():
        out = fn(clip, np.random.default_rng(1))
        assert out.shape == clip.shape and out.dtype == np.uint8, name
    noisy = salt_pepper(clip, 0.15, np.random.default_rng(1))
    err = [np.abs(x.astype(int) - clip).mean() for x in (noisy, median_filter(noisy))]
    assert err[1] < err[0] / 5                             # the median filter removes impulses
    assert (background_only(clip)[..., 0] == 220).sum() < 0.05 * (clip[..., 0] == 220).sum()
