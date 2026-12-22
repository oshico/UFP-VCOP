"""Validation accuracy of every trained model on degraded, repaired and "probe" versions of the clips.

On clean validation all k reach ~100 %, so they cannot be compared. Here the same videos are
degraded with the operations of the lectures (vcop/degrade.py). It is an EVALUATION only: nothing is
trained or selected with these clips, and it complements, not replaces, the clean results.

    python robustness.py                 # models found in runs/: k0, k1, k2 and classic
    python robustness.py --only clean blur low_light
"""
import argparse
import json
import time
import zlib
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import torch

from classic import select
from train import amp_setup
from vcop.classic.features import clip_features
from vcop.data import load_clip, load_split, to_model_input
from vcop.degrade import conditions
from vcop.model import build_model, load_trainable
from vcop.utils import env_info, load_config, worker_pool


def _job(job, cfg, with_features):
    """Degraded clip (+ hand-crafted features). The noise depends only on the video and on the
    condition, so all the models are tested on exactly the same pixels."""
    path, clip, index = job
    name, level, _, fn = conditions()[index]             # lambdas cannot be sent to a process
    key = f"{Path(path).name}|{name}{level}"
    clip = fn(clip, np.random.default_rng([cfg["seed"], zlib.crc32(key.encode())]))
    return clip, clip_features(clip, cfg) if with_features else None


@torch.no_grad()
def predict(model, clips, transform, device, amp_dtype):
    x = torch.stack([transform(torch.from_numpy(c).permute(0, 3, 1, 2)) for c in clips]).to(device)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
        return model(pixel_values=x).logits.argmax(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", help="subset of condition names")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    runs = Path(cfg["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = amp_setup(device)
    df = load_split(cfg, "validation")
    y = df.label.to_numpy()

    nets = {f"k={k}": load_trainable(build_model(cfg), runs / f"k{k}" / "best.pt").eval().to(device)
            for k in (0, 1, 2) if (runs / f"k{k}" / "best.pt").exists()}
    classic_path = runs / "classic" / "model.joblib"
    classic = joblib.load(classic_path) if classic_path.exists() else None  # our own file
    feature_cfg = classic["cfg"] if classic else cfg
    transform = to_model_input(cfg)

    rows, t0 = [], time.perf_counter()
    with worker_pool(cfg) as pool:
        videos = list(pool.map(partial(load_clip, cfg=cfg), df.path))  # decoded once, ~0.5 GB
        for index, (name, level, repaired, _) in enumerate(conditions()):
            if args.only and name not in args.only:
                continue
            preds, feats, bs = {m: [] for m in nets}, [], cfg["batch_size"]
            for i in range(0, len(df), bs):                # one batch at a time: constant memory
                job = partial(_job, cfg=feature_cfg, with_features=classic is not None)
                clips, fs = zip(*pool.map(job, [(p, v, index) for p, v in zip(df.path[i:i + bs], videos[i:i + bs])]))
                feats += fs
                for m, net in nets.items():
                    preds[m].append(predict(net, clips, transform, device, amp_dtype))
            acc = {m: float((np.concatenate(p) == y).mean()) for m, p in preds.items()}
            if classic:
                stacked = {f: np.stack([x[f] for x in feats]) for f in classic["families"]}
                p = classic["model"].predict(select(stacked, classic["families"]))
                acc["classic"] = float((p == y).mean())
            rows.append({"condition": name, "severity": level, "repaired": repaired, "acc": acc})
            print(f"{name:<16}{level or '-'}{' repaired' if repaired else '':<10} "
                  + "  ".join(f"{m} {a:.3f}" for m, a in acc.items())
                  + f"   [{time.perf_counter() - t0:.0f} s]", flush=True)
    (runs / "robustness.json").write_text(json.dumps(
        {"env": env_info(), "n_videos": len(df), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
