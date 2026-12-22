"""Controlled degradations of a clip and the lecture technique that should repair each one.

Every function maps a uint8 RGB clip (T, H, W, 3) to another one of the same shape. The severities
were fixed before seeing any result; gamma 3-4-5 and sigma 64 are the values used in the slides.
"""
import cv2
import numpy as np

from .classic.segmentation import background_image, segment


def _u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _per_frame(clip, fn):
    return np.stack([fn(f) for f in clip])


# ---- degradations -------------------------------------------------------------------------
def gaussian_noise(clip, sigma, rng):                     # M2 s.22-24, M4 s.93
    return _u8(clip + rng.normal(0, sigma, clip.shape).astype(np.float32))


def salt_pepper(clip, p, rng):                            # impulse noise, M2 s.57
    r, out = rng.random(clip.shape[:3], dtype=np.float32), clip.copy()
    out[r < p / 2] = 0
    out[r > 1 - p / 2] = 255
    return out


def low_light(clip, gamma, rng=None):                     # power law s = c r^gamma, M2 s.9-12
    return cv2.LUT(clip.reshape(len(clip), -1), _u8(255 * (np.arange(256) / 255) ** gamma)
                   ).reshape(clip.shape)


def low_contrast(clip, factor, rng=None):                 # narrow histogram, M2 s.29
    mean = clip.mean()
    return _u8(mean + factor * (clip.astype(np.float32) - mean))


def blur(clip, sigma, rng=None):                          # Gaussian low-pass, M2 s.54-56, MA s.47
    return _per_frame(clip, lambda f: cv2.GaussianBlur(f, (0, 0), sigma))


def grayscale(clip, _=None, rng=None):                    # M4 s.11
    return _per_frame(clip, lambda f: cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY),
                                                   cv2.COLOR_GRAY2RGB))


# ---- probes: what does the model rely on? ---------------------------------------------------
SEG = {"segmentation": "median", "min_threshold": 15}


def static(clip, _=None, rng=None):
    """Middle frame repeated: no motion at all."""
    return np.repeat(clip[len(clip) // 2][None], len(clip), 0)


def shuffled(clip, _=None, rng=None):
    """Same frames in random order: appearance kept, temporal order destroyed."""
    return clip[rng.permutation(len(clip))]


def background_only(clip, _=None, rng=None):
    """Moving regions replaced by the background model (M5 s.71-73): the scene without the action."""
    return np.where(_grown(clip)[..., None] > 0, background_image(clip)[None], clip)


def foreground_only(clip, _=None, rng=None):
    """Everything except the moving regions painted mid-grey: the action without the scene."""
    return np.where(_grown(clip)[..., None] > 0, clip, np.uint8(128))


def _grown(clip):
    """Dilated mask (M3 s.9): the margin avoids leaving a visible outline of the actor."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return _per_frame(segment(clip, SEG), lambda m: cv2.dilate(m, kernel))


# ---- repairs --------------------------------------------------------------------------------
def gaussian_filter(clip):                                # M2 s.55
    return _per_frame(clip, lambda f: cv2.GaussianBlur(f, (5, 5), 1))


def median_filter(clip):                                  # order-statistic filter, M2 s.57
    return _per_frame(clip, lambda f: cv2.medianBlur(f, 5))


def equalize_value(clip):
    """Histogram equalisation of V only: equalising R, G, B separately changes the colours (M4 s.75)."""
    def fn(f):
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        hsv[..., 2] = cv2.equalizeHist(hsv[..., 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return _per_frame(clip, fn)


def contrast_stretch(clip):                               # piecewise-linear stretching, M2 s.13
    lo, hi = np.percentile(clip, (1, 99))
    return _u8((clip.astype(np.float32) - lo) * 255 / max(hi - lo, 1))


def laplacian_sharpen(clip):                              # g = f - Laplacian(f), M2 s.60-62
    return _per_frame(clip, lambda f: _u8(f - cv2.Laplacian(f.astype(np.float32), -1)))


# name: (degradation, severities, repair)
CORRUPTIONS = {
    "gaussian_noise": (gaussian_noise, (20, 40, 64), gaussian_filter),
    "salt_pepper": (salt_pepper, (0.05, 0.15, 0.30), median_filter),
    "low_light": (low_light, (3, 4, 5), equalize_value),
    "low_contrast": (low_contrast, (0.5, 0.25, 0.1), contrast_stretch),
    "blur": (blur, (2, 4, 8), laplacian_sharpen),
}
PROBES = {"grayscale": grayscale, "static": static, "shuffled": shuffled,
          "background_only": background_only, "foreground_only": foreground_only}


def conditions():
    """[(name, severity index or 0, repaired?, function(clip, rng))], starting with the clean clip."""
    out = [("clean", 0, False, lambda c, rng: c)]
    for name, (fn, levels, repair) in CORRUPTIONS.items():
        for i, level in enumerate(levels, 1):
            out.append((name, i, False, lambda c, rng, fn=fn, v=level: fn(c, v, rng)))
            out.append((name, i, True,
                        lambda c, rng, fn=fn, v=level, fix=repair: fix(fn(c, v, rng))))
    return out + [(n, 0, False, lambda c, rng, fn=fn: fn(c, None, rng)) for n, fn in PROBES.items()]
