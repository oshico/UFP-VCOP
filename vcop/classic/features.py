"""Clip -> feature vector, organised in families so that each one can be evaluated alone."""
import cv2
import numpy as np

from .descriptors import (SHAPE_NAMES, edge_map, grid_density, hog, hsv_histogram, lbp_histogram,
                          shape_descriptors, temporal_spectrum)
from .segmentation import segment

APPEARANCE = ["hog", "lbp", "color", "edges"]   # what the scene looks like
MOTION = ["shape", "motion", "motion_hog"]      # what moves, where and how (need segmentation)
FEATURE_SETS = {**{f: [f] for f in APPEARANCE + MOTION},
                "appearance": APPEARANCE, "motion_all": MOTION, "all": APPEARANCE + MOTION}


def motion_image(masks, size):
    """Fraction of the clip during which each pixel was moving, as a grey-level image."""
    img = (masks.astype(np.float32).mean(0) * 255).astype(np.uint8)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def clip_features(clip, cfg):
    """uint8 RGB clip (T, H, W, 3) -> {family: 1-D float32 vector}."""
    size = cfg["hog_size"]
    small = [cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in clip]
    masks, steps = segment(clip, cfg, return_steps=True)
    shape = np.stack([shape_descriptors(m) for m in masks])
    grid = np.stack([grid_density(m) for m in masks])
    col = SHAPE_NAMES.index
    spectra = [temporal_spectrum(shape[:, col(s)]) for s in ("area", "cx", "cy")]
    feats = {
        "hog": np.mean([hog(f) for f in small], 0),
        "lbp": np.mean([lbp_histogram(g) for g in steps["gray"]], 0),
        "color": np.mean([hsv_histogram(f) for f in clip], 0),
        "edges": np.mean([grid_density(edge_map(g)) for g in steps["gray"]], 0),
        "shape": np.concatenate([shape.mean(0), shape.std(0)]),
        "motion": np.concatenate([grid.mean(0), grid.std(0), *spectra]),
        "motion_hog": hog(motion_image(masks, size)),
    }
    return {k: v.astype(np.float32) for k, v in feats.items()}


class FamilyScaler:
    """Standardise each feature, then give every family the same total weight.

    Without this, HOG (1764 values) would drown the shape descriptors (36 values) in any
    distance or dot product. Statistics come from the training fold only.
    """

    def __init__(self, dims=None):
        self.dims = dims

    def get_params(self, deep=True):
        return {"dims": self.dims}

    def set_params(self, **p):
        self.dims = p.get("dims", self.dims)
        return self

    def fit(self, x, y=None):
        self.mean_ = x.mean(0)
        std = x.std(0)
        total = sum(self.dims)
        weight = np.concatenate([np.full(d, np.sqrt(total / (len(self.dims) * d))) for d in self.dims])
        self.scale_ = np.where(std > 1e-8, weight / np.maximum(std, 1e-8), 0)
        return self

    def transform(self, x):
        return (x - self.mean_) * self.scale_

    def fit_transform(self, x, y=None):
        return self.fit(x).transform(x)
