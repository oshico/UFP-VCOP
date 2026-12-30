"""Figures that explain the lecture pipeline and its mistakes (train/validation videos only).

    python visualize.py steps                      # one row per class, one column per step
    python visualize.py errors                     # validation videos the classic model got wrong
    python visualize.py errors --run runs/<machine>/k0   # same for a VideoMAE run
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vcop.classic.descriptors import edge_map, gradients, lbp_image, orientation_votes
from vcop.classic.segmentation import segment
from vcop.data import load_clip, load_split
from vcop.utils import load_config


def hog_image(rgb, cell=16):
    """Draw, in each cell, one stroke per orientation bin with its strength (as in M6 s.52)."""
    h, w = (s // cell * cell for s in rgb.shape[:2])
    votes = orientation_votes(*gradients(rgb[:h, :w]))
    cells = votes.reshape(h // cell, cell, w // cell, cell, 9).sum((1, 3))
    cells /= cells.max() + 1e-6
    img = np.zeros((h, w), np.float32)
    for (i, j, b), v in np.ndenumerate(cells):
        a, c = np.deg2rad(b * 20 + 90), ((j + 0.5) * cell, (i + 0.5) * cell)  # edge = gradient + 90
        d = np.array([np.cos(a), np.sin(a)]) * cell * 0.45
        stroke = cv2.line(np.zeros_like(img), *(tuple(map(int, c + s * d)) for s in (-1, 1)), 1.0)
        img = np.maximum(img, stroke * v ** 0.5)
    return img


def draw_region(rgb, mask):
    """Contour, bounding box, centroid and PCA axis of the segmented region (M6 s.5, 24, 39)."""
    out, m = rgb.copy(), cv2.moments(mask, binaryImage=True)
    if not m["m00"]:
        return out
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 2)
    x, y, w, h = cv2.boundingRect(mask)
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 200, 0), 1)
    c = np.array([m["m10"], m["m01"]]) / m["m00"]
    val, vec = np.linalg.eigh(np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"])
    d = vec[:, 1] * np.sqrt(max(val[1], 0))
    cv2.line(out, *(tuple(int(v) for v in c + s * d) for s in (-1, 1)), (255, 0, 0), 2)
    cv2.circle(out, tuple(int(v) for v in c), 4, (255, 0, 255), -1)
    return out


def steps_figure(cfg, out):
    df = load_split(cfg, "train").groupby("cls").head(1)
    titles = ["Frame", "|frame - background|", "Otsu mask", "After morphology", "Region descriptors",
              "Motion image", "Canny", "LBP", "HOG"]
    fig, axes = plt.subplots(len(df), len(titles), figsize=(1.7 * len(titles), 1.75 * len(df)),
                             squeeze=False)
    for row, path, cls in zip(axes, df.path, df.cls):
        clip = load_clip(path, cfg)
        masks, st = segment(clip, cfg, return_steps=True)
        t = int(masks.reshape(len(masks), -1).sum(1).argmax())  # frame with most movement
        images = [clip[t], np.minimum(st["diff"][t] * 3.0, 255), st["raw"][t], masks[t],
                  draw_region(clip[t], masks[t]), masks.mean(0), edge_map(st["gray"][t]),
                  lbp_image(st["gray"][t]), hog_image(clip[t])]
        for ax, img, title in zip(row, images, titles):
            ax.imshow(img, cmap="gray")
            ax.set_xticks([]), ax.set_yticks([])
            if ax in axes[0]:
                ax.set_title(title, fontsize=8)
        row[0].set_ylabel(f"{cls}\nT={st['threshold']}", fontsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "classic_steps.png", dpi=130)
    print(out / "classic_steps.png")


def errors_figure(cfg, run, out, n):
    """One video per confusion, most frequent confusions first, then two correct examples.

    run: a run folder (its validation predictions) or a predictions_<name>.csv of evaluate_test.py.
    """
    run = Path(run)
    df = pd.read_csv(run if run.suffix == ".csv" else run / "val_predictions.csv")
    wrong = df[df.cls != df.pred]
    print(f"{len(wrong)} errors of {len(df)}")
    pairs = wrong.groupby(["cls", "pred"]).agg(path=("path", "first"), count=("path", "size"))
    pairs = pairs.sort_values("count", ascending=False).head(n).reset_index()
    ok = df[df.cls == df.pred].drop_duplicates("cls").head(2).assign(count=0)
    show = pd.concat([pairs, ok[["cls", "pred", "path", "count"]]])
    if show.empty:
        return
    fig, axes = plt.subplots(len(show), 5, figsize=(9, 1.9 * len(show)), squeeze=False)
    for row, r in zip(axes, show.itertuples()):
        clip = load_clip(r.path, cfg)
        masks = segment(clip, cfg)
        for ax, i in zip(row, np.linspace(0, len(clip) - 1, 4).astype(int)):
            ax.imshow(clip[i])
        row[4].imshow(masks.mean(0), cmap="gray", vmin=0, vmax=1)
        for ax in row:
            ax.set_xticks([]), ax.set_yticks([])
        text = f"{r.cls}\n-> {r.pred} ({r.count}x)" if r.cls != r.pred else f"{r.cls}\ncorrect"
        row[0].set_ylabel(text, fontsize=7, color="tab:red" if r.cls != r.pred else "tab:green")
    axes[0][4].set_title("Motion image", fontsize=8)
    fig.tight_layout(pad=0.4)
    name = out / f"errors_{run.stem.removeprefix('predictions_')}.png"
    fig.savefig(name, dpi=130)
    plt.close(fig)
    print(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["steps", "errors"])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--run", help="run folder (default: <output_dir>/<machine>/classic)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=8, help="number of different confusions to show")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.what == "steps":
        steps_figure(cfg, out)
    else:
        from vcop.device import run_root
        errors_figure(cfg, args.run or run_root(cfg) / "classic", out, args.n)


if __name__ == "__main__":
    main()
