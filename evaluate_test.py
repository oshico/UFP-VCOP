"""Final evaluation on the TEST split. Run it once, after every decision has been taken.

    python evaluate_test.py --runs runs runs_seed1 --rehearsal   # same steps on VALIDATION only
    python evaluate_test.py --runs runs runs_seed1               # the real one -> results/test/

One folder per seed (runs/<machine>/ is found automatically). Evaluated, and nothing else:
    k=0, 1, 2 of every seed      best.pt, chosen on validation
    lecture pipeline             model.joblib, chosen by cross-validation inside train
    VideoMAE without training    label dictionary built on train by zeroshot.py; it involves no
                                 random seed, so it is evaluated once
Clean clips only: the robustness test stays on validation.

Safeguards
  1. Before the test videos are read, every model must reproduce its recorded validation accuracy.
  2. protocol.json stores the SHA-256 of all weights. With the same weights the script can be
     repeated (e.g. after a crash); with other weights it refuses, because that would be choosing
     a model on test.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import VideoMAEForVideoClassification

from classic import extract_split, select
from report import (best_epoch_row, check_same_hardware, hardware, load_json, load_runs,
                    mean_epoch_time, plot_confusions, resolve_runs_dir, write_top_confusions)
from train import evaluate
from vcop import device as dev
from vcop.data import SPLITS, ClipDataset, check_no_group_leakage, load_split
from vcop.model import build_model, load_trainable
from vcop.utils import env_info, load_config
from zeroshot import kinetics_labels

STRATEGIES = (0, 1, 2)
MACHINE_KEYS = ("video_root", "splits_dir", "num_workers", "device", "output_dir", "run_tag")
RUN_KEYS = MACHINE_KEYS + ("k", "seed")  # everything else must be equal in all the runs


# ---- what will be evaluated -----------------------------------------------------------------
def collect(folders, cfg):
    """[{name, kind, seed, k, path, metrics}] of every model; stops if something does not match."""
    models, reference, seeds = [], None, set()
    for folder in map(resolve_runs_dir, folders):
        runs = load_runs(folder)
        missing = [k for k in STRATEGIES if k not in runs or not (folder / f"k{k}" / "best.pt").exists()]
        if missing:
            raise SystemExit(f"ERROR: {folder} has no metrics.json/best.pt for k={missing}")
        check_same_hardware(runs, None)
        seed = runs[0]["config"]["seed"]
        if seed in seeds or any(m["config"]["seed"] != seed for m in runs.values()):
            raise SystemExit(f"ERROR: {folder}: expected one new seed per folder, found "
                             f"{sorted({m['config']['seed'] for m in runs.values()})}")
        seeds.add(seed)
        for k in STRATEGIES:
            fixed = {a: b for a, b in runs[k]["config"].items() if a not in RUN_KEYS}
            reference = reference or (fixed, hardware(runs[k]["env"]))
            different = [a for a in {*fixed, *reference[0]} if fixed.get(a) != reference[0].get(a)]
            if different or hardware(runs[k]["env"]) != reference[1]:
                raise SystemExit(f"ERROR: {folder}/k{k} was trained with another configuration or "
                                 f"hardware: {different or hardware(runs[k]['env'])}")
            models.append({"name": f"k{k}_seed{seed}", "kind": "videomae", "seed": seed, "k": k,
                           "path": folder / f"k{k}" / "best.pt", "metrics": runs[k]})
        classic = folder / "classic"
        if (classic / "model.joblib").exists():
            models.append({"name": f"classic_seed{seed}", "kind": "classic", "seed": seed, "k": None,
                           "path": classic / "model.joblib", "metrics": load_json(classic / "metrics.json")})
        else:
            print(f"NOTE: no lecture pipeline in {folder}; it will not be evaluated for seed {seed}")
        if (folder / "zeroshot.json").exists() and not any(m["kind"] == "zeroshot" for m in models):
            z = load_json(folder / "zeroshot.json")
            models.append({"name": "zeroshot", "kind": "zeroshot", "seed": None, "k": None,
                           "path": folder / "zeroshot.json", "metrics": {"val": {"acc": z["acc"]}, **z}})
    if not any(m["kind"] == "zeroshot" for m in models):
        print("NOTE: no zeroshot.json found; VideoMAE without training will not be evaluated")
    cfg.update(reference[0])  # clip, crop and batch settings of the trained runs, not today's yaml
    return models


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or None


# ---- predictions ----------------------------------------------------------------------------
def predict_all(models, df, cfg, device, amp_dtype):
    """{model name: array of predicted class names}, in the order of df."""
    classes, preds = np.array(cfg["classes"]), {}
    loader = DataLoader(ClipDataset(df, cfg, train=False), cfg["batch_size"],
                        num_workers=cfg["num_workers"], pin_memory=dev.pin_memory(device))
    features = None
    for m in models:
        if m["kind"] == "videomae":
            net = load_trainable(build_model(cfg), m["path"]).to(device)
            preds[m["name"]] = classes[evaluate(net, loader, device, amp_dtype)["p"]]
        elif m["kind"] == "zeroshot":
            net = VideoMAEForVideoClassification.from_pretrained(cfg["checkpoint"]).eval().to(device)
            names = kinetics_labels(net, df, cfg, device, amp_dtype)
            preds[m["name"]] = np.array([m["metrics"]["translation"].get(n, "(unknown label)")
                                         for n in names])
        else:
            saved = joblib.load(m["path"])  # our own file, written by classic.py
            features = features or extract_split(
                df, {**saved["cfg"], **{key: cfg[key] for key in MACHINE_KEYS}})
            preds[m["name"]] = classes[saved["model"].predict(select(features, saved["families"]))]
        print(f"  {m['name']:<15} accuracy {np.mean(preds[m['name']] == df.cls.to_numpy()):.4f}", flush=True)
    return preds


def check_reproduces(models, preds, df):
    """Same accuracy as recorded after training; one video of tolerance for GPU rounding."""
    for m in models:
        now, then = np.mean(preds[m["name"]] == df.cls.to_numpy()), m["metrics"]["val"]["acc"]
        if abs(now - then) > 1.001 / len(df):
            raise SystemExit(f"ERROR: {m['name']} gives {now:.4f} on validation but {then:.4f} was "
                             f"recorded. Wrong weights or preprocessing; the test was NOT read.")


# ---- statistics -----------------------------------------------------------------------------
def scores(true, pred, classes):
    p, r, f, n = precision_recall_fscore_support(true, pred, labels=classes, zero_division=0)
    return {"acc": accuracy_score(true, pred), "errors": int((true != pred).sum()),
            "macro_f1": f1_score(true, pred, labels=classes, average="macro", zero_division=0),
            "per_class": {c: {"precision": p[i], "recall": r[i], "f1": f[i], "videos": int(n[i])}
                          for i, c in enumerate(classes)},
            "confusion_matrix": confusion_matrix(true, pred, labels=classes).tolist()}


def group_bootstrap(df, n=10000, seed=0):
    """(n, videos) weights: UCF101 groups drawn with replacement inside each class.

    Clips of a group share actor and scene, so they are not independent observations; drawing
    single videos would give intervals that are too narrow.
    """
    rng, weights = np.random.default_rng(seed), np.zeros((n, len(df)))
    for _, part in df.groupby("cls"):
        ids, inverse = np.unique(part.group, return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n)
        weights[:, part.index] = draws[:, inverse]
    return weights / weights.sum(1, keepdims=True)


def interval(weights, value):
    """95 % percentile interval of a per-video quantity (hit rate, or difference of hit rates)."""
    return [float(v) for v in np.percentile(weights @ value, [2.5, 97.5])]


# ---- tables ---------------------------------------------------------------------------------
def pct(x):
    return f"{100 * x:.1f}"


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def write_tables(models, result, bench, split, out):
    nets = {k: [m for m in models if m["k"] == k] for k in STRATEGIES}
    seeds = [m["seed"] for m in nets[0]]
    by_name = result["models"]

    def row(label, fn):
        return [label] + [" / ".join(fn(m) for m in nets[k]) for k in STRATEGIES]

    rows = [row("Total parameters", lambda m: f"{m['metrics']['parameters']['total']:,}")]
    rows += [row("Trainable parameters", lambda m: f"{m['metrics']['parameters']['trainable']:,}")]
    rows = [[r[0]] + [v.split(" / ")[0] for v in r[1:]] for r in rows]  # the same for every seed
    rows += [row(f"**{split} accuracy (%)**", lambda m: pct(by_name[m["name"]]["acc"])),
             ["Mean of the seeds [95 % CI]"] + [
                 f"{pct(result['k'][str(k)]['acc'])} [{', '.join(map(pct, result['k'][str(k)]['ci95']))}]"
                 for k in STRATEGIES],
             row("Macro-F1 (%)", lambda m: pct(by_name[m["name"]]["macro_f1"])),
             row("Errors", lambda m: str(by_name[m["name"]]["errors"])),
             row("Training time (min)", lambda m: f"{m['metrics']['train_time_s'] / 60:.1f}"),
             row("Epochs run (selected)", lambda m: f"{m['metrics']['epochs_run']} ({m['metrics']['best_epoch']})"),
             row("Training time per epoch (s)", lambda m: f"{mean_epoch_time(m['metrics']):.1f}"),
             row("Peak GPU memory (GB)", lambda m: str(m["metrics"]["peak_gpu_mem_gb"] or "n/a"))]
    text = [f"Values separated by `/` are the seeds {' / '.join(map(str, seeds))}. "
            f"GPU: {nets[0][0]['metrics']['env'].get('gpu')} "
            f"({nets[0][0]['metrics']['env'].get('precision')}). {result['n_videos']} videos.", "",
            table(["", *(f"k={k}" for k in STRATEGIES)], rows),
            "Total training time depends on when early stopping acted; compare the time per epoch"
            + (" and the step time in `comparison.md`." if bench else "."), "",
            "**Differences between strategies** (percentage points, mean of the seeds):", "",
            table(["", "Difference", "95 % CI", "Each seed", "Supported?"],
                  [[d["name"], f"{100 * d['diff']:+.1f}", f"[{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]",
                    " / ".join(f"{100 * s:+.1f}" for s in d["per_seed"]), "yes" if d["supported"] else "no"]
                   for d in result["differences"]]),
            "Rule fixed before the evaluation: a difference is supported only if its interval excludes 0 "
            "and it has the same sign in every seed. The interval covers the choice of test videos "
            "(bootstrap of UCF101 groups), not the variation between training runs."]
    (out / "comparison.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    rows = []
    for m in models:
        train = {"videomae": lambda: best_epoch_row(m["metrics"])["train_acc"],
                 "classic": lambda: m["metrics"]["selected"]["train_acc"]}.get(m["kind"], lambda: None)()
        val, now = m["metrics"]["val"]["acc"], by_name[m["name"]]["acc"]
        rows.append([m["name"], "-" if train is None else pct(train), pct(val), pct(now), f"{100 * (now - val):+.1f}"])
    (out / "train_val_test.md").write_text(
        "Accuracy (%). For VideoMAE, train accuracy is measured during the selected epoch, on "
        "augmented clips.\n\n" + table(["Model", "Train", "Validation", split, f"{split} - validation"], rows),
        encoding="utf-8")

    lines = []
    for title, members in [*((f"k={k}", nets[k]) for k in STRATEGIES),
                           ("Lecture pipeline", [m for m in models if m["kind"] == "classic"]),
                           ("VideoMAE without training", [m for m in models if m["kind"] == "zeroshot"])]:
        if members:
            per = [by_name[m["name"]]["per_class"] for m in members]
            lines += [f"### {title}" + (f" (mean of {len(per)} seeds)" if len(per) > 1 else ""), "",
                      table(["Class", "Videos", "Precision", "Recall", "F1"],
                            [[c, per[0][c]["videos"], *(pct(np.mean([p[c][x] for p in per]))
                                                        for x in ("precision", "recall", "f1"))] for c in per[0]])]
    (out / "per_class.md").write_text("Values in %.\n\n" + "\n".join(lines), encoding="utf-8")


def write_errors(models, preds, df, out):
    """Every video that some VideoMAE run got wrong: the same videos in all runs point to the video
    (or its label), errors in a single run point to chance in training."""
    nets = [m["name"] for m in models if m["kind"] == "videomae"]
    wrong = np.stack([preds[n] != df.cls for n in nets])
    order = [i for i in np.argsort(-wrong.sum(0), kind="stable") if wrong[:, i].any()]
    rows = [[Path(df.path[i]).name, df.cls[i], f"{wrong[:, i].sum()}/{len(nets)}",
             ", ".join(f"{n}: {preds[n][i]}" for n, w in zip(nets, wrong[:, i]) if w)] for i in order]
    (out / "videomae_errors.md").write_text(
        table(["Video", "True class", "Runs that fail", "Predictions"], rows) if rows
        else "No VideoMAE run made any error.\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="one run folder per seed")
    ap.add_argument("--rehearsal", action="store_true", help="use validation; the test is not read")
    ap.add_argument("--out", help="default: results/test, or results_rehearsal")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="machine settings, e.g. device=xpu num_workers=6")
    args = ap.parse_args()
    if bad := [s for s in args.set if s.split("=")[0] not in MACHINE_KEYS]:
        ap.error(f"only machine settings can change here ({', '.join(MACHINE_KEYS)}): {bad}")
    cfg = load_config(args.config, args.set)
    cfg["debug_per_class"] = None
    models = collect(args.runs, cfg)
    if cfg["debug_per_class"] and not args.rehearsal:
        raise SystemExit("ERROR: these runs were trained on a debug subset")
    out = Path(args.out or ("results_rehearsal" if args.rehearsal else "results/test"))

    hashes = {m["name"]: sha256(m["path"]) for m in models}
    protocol = out / "protocol.json"
    if not args.rehearsal and protocol.exists() and load_json(protocol)["sha256"] != hashes:
        raise SystemExit(f"ERROR: the test was already used with other weights ({protocol}). "
                         f"Evaluating new ones would be choosing a model on test.")

    device = dev.select(cfg["device"])
    amp_dtype, use_scaler = dev.amp_setup(device)
    env = env_info(device, amp_dtype, use_scaler)
    if hardware(env) != hardware(models[0]["metrics"]["env"]):
        print(f"NOTE: trained on {hardware(models[0]['metrics']['env'])}, evaluating on {hardware(env)}")
    splits = {s: load_split(cfg, s) for s in SPLITS}
    check_no_group_leakage(splits)

    print("Validation: every model must reproduce its recorded accuracy")
    df = splits["validation"]
    preds = predict_all(models, df, cfg, device, amp_dtype)
    check_reproduces(models, preds, df)
    out.mkdir(parents=True, exist_ok=True)
    if not args.rehearsal:
        # written BEFORE reading the test: from here on, these weights are final
        if not protocol.exists():
            protocol.write_text(json.dumps({
                "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_commit(), "sha256": hashes}, indent=2))
        df = splits["test"]
        print(f"TEST: {len(df)} videos")
        preds = predict_all(models, df, cfg, device, amp_dtype)

    true, classes = df.cls.to_numpy(), cfg["classes"]
    weights = group_bootstrap(df)
    hits = {name: (p == true).astype(float) for name, p in preds.items()}
    result = {"split": "validation (rehearsal)" if args.rehearsal else "test", "n_videos": len(df),
              "env": env, "models": {n: scores(true, p, classes) for n, p in preds.items()}, "k": {}}
    for name, h in hits.items():
        result["models"][name]["ci95"] = interval(weights, h)
    seeds = [m["seed"] for m in models if m["k"] == 0]
    mean = {k: np.mean([hits[f"k{k}_seed{s}"] for s in seeds], 0) for k in STRATEGIES}
    for k in STRATEGIES:
        result["k"][str(k)] = {"acc": float(mean[k].mean()), "ci95": interval(weights, mean[k])}
    result["differences"] = []
    for a, b in ((1, 0), (2, 0), (2, 1)):
        per_seed = [float((hits[f"k{a}_seed{s}"] - hits[f"k{b}_seed{s}"]).mean()) for s in seeds]
        ci = interval(weights, mean[a] - mean[b])
        same_sign = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
        result["differences"].append({"name": f"k={a} - k={b}", "diff": float(np.mean(per_seed)),
                                      "per_seed": per_seed, "ci95": ci,
                                      "supported": bool(same_sign and (ci[0] > 0 or ci[1] < 0))})
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    for name, p in preds.items():
        df[["path", "cls"]].assign(pred=p).to_csv(out / f"predictions_{name}.csv", index=False)

    split = "Validation" if args.rehearsal else "Test"
    bench = Path("results/comparison.md").exists()
    write_tables(models, result, bench, split, out)
    write_errors(models, preds, df, out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visualize import errors_figure
    sources = {}  # one matrix per approach, adding the seeds
    for label, members in [*((f"k={k}", [f"k{k}_seed{s}" for s in seeds]) for k in STRATEGIES),
                           ("classic", [m["name"] for m in models if m["kind"] == "classic"])]:
        if members:
            cms = [np.array(result["models"][n]["confusion_matrix"]) for n in members]
            acc = np.mean([result["models"][n]["acc"] for n in members])
            sources[label] = (classes, np.sum(cms, 0), acc)
    title = f"{split}, {len(seeds)} seeds added" if len(seeds) > 1 else split
    plot_confusions(sources, out, plt, title=title)
    write_top_confusions(sources, out)
    for name in preds:
        if name != "zeroshot":
            errors_figure(cfg, out / f"predictions_{name}.csv", out, 8)

    for name in ("comparison", "train_val_test"):
        print("\n" + (out / f"{name}.md").read_text(encoding="utf-8"))
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
