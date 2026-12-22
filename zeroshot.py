"""How much does the checkpoint already know? VideoMAE with its ORIGINAL Kinetics-400 head.

No weight is trained. Each video gets its most likely Kinetics label; every Kinetics label is then
translated to the UCF101 class that produces it most often in TRAIN, and that dictionary is applied
to validation. A high accuracy means the task was mostly solved before our training started.

    python zeroshot.py
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import VideoMAEForVideoClassification

from train import amp_setup
from vcop.data import ClipDataset, load_split
from vcop.utils import env_info, load_config, seed_everything


@torch.no_grad()
def kinetics_labels(model, df, cfg, device, amp_dtype):
    loader = DataLoader(ClipDataset(df, cfg, train=False), cfg["batch_size"],
                        num_workers=cfg["num_workers"])
    out = []
    for x, _ in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            out += model(pixel_values=x.to(device)).logits.argmax(1).tolist()
    return [model.config.id2label[i] for i in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = amp_setup(device)
    model = VideoMAEForVideoClassification.from_pretrained(cfg["checkpoint"]).eval().to(device)

    train, val = load_split(cfg, "train"), load_split(cfg, "validation")
    votes = defaultdict(Counter)
    for name, cls in zip(kinetics_labels(model, train, cfg, device, amp_dtype), train.cls):
        votes[name][cls] += 1
    translate = {name: c.most_common(1)[0][0] for name, c in votes.items()}

    names = kinetics_labels(model, val, cfg, device, amp_dtype)
    pred = [translate.get(n, "(unknown label)") for n in names]  # unseen in train -> counted as error
    per_class = {}
    for c in cfg["classes"]:
        idx = [i for i, t in enumerate(val.cls) if t == c]
        per_class[c] = {"recall": sum(pred[i] == c for i in idx) / max(len(idx), 1),
                        "top_kinetics_labels": Counter(names[i] for i in idx).most_common(3)}
        print(f"{c:<17} recall {per_class[c]['recall']:.2f}  {per_class[c]['top_kinetics_labels']}")
    acc = accuracy_score(val.cls, pred)
    f1 = f1_score(val.cls, pred, labels=cfg["classes"], average="macro", zero_division=0)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "zeroshot.json").write_text(json.dumps(
        {"env": env_info(), "acc": acc, "macro_f1": f1, "per_class": per_class,
         "translation": translate}, indent=2))
    print(f"no training: val acc {acc:.4f}, macro-F1 {f1:.4f}")


if __name__ == "__main__":
    main()
