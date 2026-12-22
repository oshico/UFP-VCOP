"""Moving-region segmentation of a clip, step by step as in the lectures.

    grey -> Gaussian 5x5 -> |frame - background| -> Otsu threshold -> opening/closing
         -> hole filling -> small components removed -> binary mask per frame

Slide references: M2 = spatial filtering, M3 = morphology, M5 = segmentation.
"""
import cv2
import numpy as np


def to_gray(clip):
    """RGB -> Y = 0.299R + 0.587G + 0.114B (M4 s.11), then Gaussian smoothing (M2 s.54-56)."""
    return np.stack([cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (5, 5), 0) for f in clip])


def otsu_threshold(img):
    """Otsu's threshold from the histogram (M5 s.50), written out instead of calling cv2.

    For every t the pixels are split in {<= t} and {> t}; the best t minimises the within-class
    variance q1*v1 + q2*v2, which is the same as maximising q1*q2*(m1 - m2)^2.
    """
    p = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=256).astype(float)
    p /= p.sum()
    q1 = p.cumsum()
    q2 = 1 - q1
    m = (p * np.arange(256)).cumsum()          # cumulative mean, m[-1] = global mean
    valid = (q1 > 1e-6) & (q2 > 1e-6)
    if not valid.any():                        # constant image: nothing to separate
        return 255
    between = np.zeros(256)
    between[valid] = (m[-1] * q1[valid] - m[valid]) ** 2 / (q1[valid] * q2[valid])
    return int(between.argmax())


def difference_images(gray, method, k=5, alpha=0.05, t_min=15):
    """|frame - reference| for each frame (M5 s.69-75).

    frame_diff  reference = previous sampled frame (simplest method, M5 s.75)
    average     background = mean of the first k frames, then a running update of the pixels
                that look like background (pipeline of M5 s.72-73)
    median      background = temporal median of the whole clip. UCF101 has no "empty scene"
                frames: the actor is visible from frame 0, so the mean leaves a ghost, while the
                median (order-statistic filter, M2 s.57) ignores whatever is there < 50 % of the time
    """
    if method == "frame_diff":
        prev = np.concatenate([gray[1:2], gray[:-1]])     # frame 0 is compared with frame 1
        return np.stack([cv2.absdiff(a, b) for a, b in zip(gray, prev)])
    if method == "median":
        bg = background_image(gray)
        return np.stack([cv2.absdiff(f, bg) for f in gray])
    if method == "average":
        bg, out = gray[:k].mean(0), []
        for f in gray:
            d = np.abs(f - bg)
            out.append(d)
            bg = np.where(d <= t_min, (1 - alpha) * bg + alpha * f, bg)
        return np.stack(out).round().astype(np.uint8)
    raise ValueError(f"Unknown segmentation method: {method}")


def background_image(frames):
    """Temporal median of the clip (works for grey and colour frames)."""
    return np.median(frames, axis=0).astype(np.uint8)


def fill_holes(mask):
    """Hole = component of the complement that does not touch the border (M3 s.54)."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    _, lab = cv2.connectedComponents((padded == 0).astype(np.uint8), connectivity=4)
    return (lab != lab[0, 0]).astype(np.uint8)[1:-1, 1:-1]


def clean_mask(mask, min_area=0.002):
    """Opening (removes noise), closing (joins parts), hole filling, small regions out (M3)."""
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk)
    mask = fill_holes(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, big))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)   # M3 s.57
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area * mask.size
    keep[0] = False                                       # label 0 is the background
    return keep[lab].astype(np.uint8)


def segment(clip, cfg, return_steps=False):
    """uint8 RGB clip (T, H, W, 3) -> binary masks (T, H, W) with values 0/1.

    One threshold per clip: T = max(15, Otsu). Otsu always splits the histogram in two, even
    when nothing moves; the floor of 15 grey levels (value of M5 s.75) avoids segmenting noise.
    """
    gray = to_gray(clip)
    diff = difference_images(gray, cfg["segmentation"], t_min=cfg["min_threshold"])
    t = max(cfg["min_threshold"], otsu_threshold(diff))
    raw = (diff > t).astype(np.uint8)
    masks = np.stack([clean_mask(m) for m in raw])
    if return_steps:
        return masks, {"gray": gray, "diff": diff, "raw": raw, "threshold": t}
    return masks
