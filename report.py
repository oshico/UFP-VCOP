"""Aggregate all the runs into the comparison tables and figures (validation only).

    python report.py --runs runs/<machine>  # reads k*/metrics.json (+ benchmark.json) there
    python report.py --runs runs/<machine> --out results
    (runs from train.py go to runs/<machine>/, see run_tag in configs/base.yaml)

Writes to --out (small files, meant to be committed): comparison.md/.csv, per_class.md,
top_confusions.md, confusion_*.png, curves.png, and a copy of every raw metrics file. If they
were run: pipelines.md (no training vs. lecture pipeline vs. VideoMAE), classic_ablation.md,
robustness.md and robustness.png.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

COLORS = {"k=0": "#257de0", "k=1": "#f47230", "k=2": "#00b894", "classic": "#666666"}


def load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def resolve_runs_dir(runs_dir):
    """Accept runs/ as well as runs/<machine>/: if runs/ holds no run itself but exactly one machine
    folder, use that one; with several, ask which (never mix machines silently)."""
    runs_dir = Path(runs_dir)
    def has_runs(d):
        return any(d.glob("k*/metrics.json")) or (d / "classic" / "metrics.json").exists()
    if has_runs(runs_dir) or not runs_dir.is_dir():
        return runs_dir
    machines = sorted(d for d in runs_dir.iterdir() if d.is_dir() and has_runs(d))
    if len(machines) == 1:
        print(f"Using {machines[0]}")
        return machines[0]
    if machines:
        raise SystemExit(f"{runs_dir} holds runs from several machines; choose one with --runs:\n"
                         + "\n".join(f"  {d}" for d in machines))
    return runs_dir


def load_runs(runs_dir):
    runs = {}
    for path in sorted(Path(runs_dir).glob("k*/metrics.json")):
        m = json.loads(path.read_text())
        runs[m["config"]["k"]] = m
    return dict(sorted(runs.items()))


HARDWARE_KEYS = ("backend", "gpu", "precision")


def hardware(env):
    """(backend, gpu, precision) of a run; None where an older metrics.json did not record it."""
    return tuple(env.get(key) for key in HARDWARE_KEYS)


def check_same_hardware(runs, bench, allow_mixed=False):
    """The k=0,1,2 comparison is only valid if all runs used the same GPU model and precision
    (fp16 on a GTX 1650 Super vs. bf16 on an Arc B580, or CUDA vs. XPU, would be confounded with k).
    Raises SystemExit unless allow_mixed; returns the list of warnings printed."""
    sources = {f"k={k}": m["env"] for k, m in runs.items()}
    if bench:
        sources["benchmark"] = bench["env"]
    seen = {name: hardware(env) for name, env in sources.items()}
    warnings = []
    if any(None in hw for hw in seen.values()):
        old = [name for name, hw in seen.items() if None in hw]
        warnings.append(f"WARNING: {', '.join(old)} predate backend/precision logging; "
                        f"only the GPU name can be compared for them.")
    for i, key in enumerate(HARDWARE_KEYS):
        values = {name: hw[i] for name, hw in seen.items() if hw[i] is not None}
        if len(set(values.values())) > 1:
            detail = ", ".join(f"{name}: {v}" for name, v in values.items())
            msg = f"runs differ in {key} ({detail}); the k comparison is not valid."
            if not allow_mixed:
                raise SystemExit(f"ERROR: {msg}\nRe-run them on the same GPU type, or pass "
                                 f"--allow-mixed to write the tables anyway (marked as mixed).")
            warnings.append(f"WARNING: {msg}")
    for w in warnings:
        print(w)
    return warnings


def best_epoch_row(m):
    return m["history"][m["best_epoch"] - 1]


def mean_epoch_time(m):
    times = [h["epoch_time_s"] for h in m["history"] if "epoch_time_s" in h]
    return sum(times) / len(times) if times else m["train_time_s"] / m["epochs_run"]


def data_wait_share(m):
    wait = [h["data_wait_s"] for h in m["history"] if "data_wait_s" in h]
    times = [h["epoch_time_s"] for h in m["history"] if "epoch_time_s" in h]
    return 100 * sum(wait) / sum(times) if wait and sum(times) else None


def fmt(v, spec="", suffix=""):
    return "n/a" if v is None else f"{v:{spec}}{suffix}"


def comparison_rows(runs, bench):
    """(label, [value per k]) rows; every value is already formatted."""
    def per_k(fn):
        return [fn(m) for m in runs.values()]

    rows = [
        ("Total parameters", per_k(lambda m: f"{m['parameters']['total']:,}")),
        ("Trainable parameters", per_k(lambda m: f"{m['parameters']['trainable']:,}")),
        ("Trainable (% of total)", per_k(
            lambda m: f"{100 * m['parameters']['trainable'] / m['parameters']['total']:.2f}")),
        ("**Validation accuracy**", per_k(lambda m: f"**{m['val']['acc']:.4f}**")),
        ("Validation macro-F1", per_k(lambda m: f"{m['val']['macro_f1']:.4f}")),
        ("Validation loss", per_k(lambda m: f"{m['val']['loss']:.4f}")),
        ("Train accuracy (best epoch)", per_k(lambda m: f"{best_epoch_row(m)['train_acc']:.4f}")),
        ("Train - val accuracy (best epoch)", per_k(
            lambda m: f"{best_epoch_row(m)['train_acc'] - best_epoch_row(m)['val_acc']:+.4f}")),
        ("Best epoch", per_k(lambda m: str(m["best_epoch"]))),
        ("Epochs run (max %d)" % next(iter(runs.values()))["config"]["epochs"],
         per_k(lambda m: str(m["epochs_run"]))),
        ("Training time (min)", per_k(lambda m: f"{m['train_time_s'] / 60:.1f}")),
        ("Training time per epoch (s)", per_k(lambda m: f"{mean_epoch_time(m):.1f}")),
        ("Time waiting for data (% of epoch)", per_k(
            lambda m: fmt(data_wait_share(m), ".0f", " %"))),
        ("Peak GPU memory, real run (GB)", per_k(lambda m: fmt(m["peak_gpu_mem_gb"]))),
        ("GPU", per_k(lambda m: m["env"]["gpu"])),
        ("Backend / precision", per_k(
            lambda m: f"{m['env'].get('backend', 'n/a')} / {m['env'].get('precision', 'n/a')}")),
    ]
    if bench:
        res = bench["results"]
        def from_bench(key, spec=""):
            return [fmt(res[str(k)][key], spec) if str(k) in res else "n/a" for k in runs]
        rows += [
            ("Synthetic step time (ms, no data loading)", from_bench("step_ms", ".1f")),
            ("Synthetic throughput (clips/s)", from_bench("clips_per_s", ".1f")),
            ("Synthetic peak GPU memory (GB)", from_bench("peak_gpu_mem_gb")),
        ]
    return rows


def write_comparison(runs, bench, out, warnings=()):
    rows = comparison_rows(runs, bench)
    head = ["Metric"] + [f"k={k}" for k in runs]
    md = [f"> {w}" for w in warnings] + ([""] if warnings else [])
    md += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join([label, *values]) + " |" for label, values in rows]
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows([[label.replace("*", ""), *[v.replace("*", "") for v in values]]
                          for label, values in rows])


def write_per_class(runs, out):
    classes = next(iter(runs.values()))["config"]["classes"]
    head = ["Class", "Support"] + [f"{name} {k if k == 'classic' else f'k={k}'}" for k in runs for name in ("P", "R", "F1")]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in classes:
        cells = [c, str(int(next(iter(runs.values()))["val"]["report"][c]["support"]))]
        for m in runs.values():
            r = m["val"]["report"][c]
            cells += [f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1-score']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    (out / "per_class.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def confusion_sources(runs, classic):
    """{name: (classes, matrix, accuracy)} for every model that has a validation confusion matrix."""
    models = {f"k={k}": m for k, m in runs.items()}
    if classic:
        models["classic"] = classic
    return {n: (m["config"]["classes"], np.array(m["val"]["confusion_matrix"]), m["val"]["acc"])
            for n, m in models.items()}


def write_top_confusions(sources, out, top=5):
    lines = []
    for name, (classes, cm, _) in sources.items():
        pairs = [(int(cm[i, j]), classes[i], classes[j])
                 for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
        pairs.sort(reverse=True)
        lines.append(f"### {name}  ({int(cm.sum() - np.trace(cm))} errors of {int(cm.sum())})")
        lines += [f"- {n}x  {t} -> {p}" for n, t, p in pairs[:top]] or ["- no errors"]
        lines.append("")
    (out / "top_confusions.md").write_text("\n".join(lines), encoding="utf-8")


def write_pipelines(runs, classic, zeroshot, out):
    """The three levels of lecture M7 s.2 side by side, on the same validation videos."""
    lines = ["| Pipeline | Learned from our videos | Val accuracy | Val macro-F1 | Train - val accuracy |",
             "|---|---|---|---|---|"]
    if classic:
        c = classic["selected"]
        lines.append(f"| Hand-crafted ({c['features']}) + {c['classifier']} | classifier | "
                     f"{c['val_acc']:.4f} | {c['val_macro_f1']:.4f} | {c['train_acc'] - c['val_acc']:+.4f} |")
    if zeroshot:
        lines.append(f"| VideoMAE, original Kinetics head | nothing (label dictionary only) | "
                     f"{zeroshot['acc']:.4f} | {zeroshot['macro_f1']:.4f} | n/a |")
    for k, m in runs.items():
        gap = best_epoch_row(m)["train_acc"] - m["val"]["acc"]
        lines.append(f"| VideoMAE k={k} | {m['parameters']['trainable']:,} parameters | "
                     f"{m['val']['acc']:.4f} | {m['val']['macro_f1']:.4f} | {gap:+.4f} |")
    (out / "pipelines.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ablation(classic, runs_dir, out):
    def row(r, seg):
        return (f"| {r['features']} | {r['classifier']} | {seg} | {r['cv_acc']:.3f} +- {r['cv_std']:.3f} | "
                f"{r['train_acc']:.3f} | {r['val_acc']:.3f} | {r['val_macro_f1']:.3f} |")
    sel = classic["selected"]
    lines = [f"Selected by cross-validation on train: **{sel['features']} + {sel['classifier']}** "
             f"{sel['params']}. Feature extraction: {classic['feature_ms_per_video']} ms per video "
             f"(wall time, {classic['config']['num_workers']} processes).", "",
             "| Features | Classifier | Segmentation | CV accuracy (train) | Train acc | Val acc | Val macro-F1 |",
             "|---|---|---|---|---|---|---|"]
    lines += [row(r, classic["config"]["segmentation"]) for r in classic["experiments"]]
    for path in sorted(Path(runs_dir).glob("seg_*/classic/metrics.json")):  # other segmentations
        m = load_json(path)
        lines += [row(r, m["config"]["segmentation"]) for r in m["experiments"]
                  if r["features"] in ("motion_all", "all") and r["classifier"] == "SVM"]
    (out / "classic_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_robustness(rob, out):
    models = list(rob["rows"][0]["acc"])
    lines = ["| Condition | Severity | Repaired | " + " | ".join(models) + " |",
             "|" + "---|" * (3 + len(models))]
    for r in rob["rows"]:
        lines.append(f"| {r['condition']} | {r['severity'] or '-'} | {'yes' if r['repaired'] else 'no'} | "
                     + " | ".join(f"{r['acc'][m]:.3f}" for m in models) + " |")
    degraded = [r for r in rob["rows"] if r["severity"] and not r["repaired"]]
    if degraded:
        lines.append("| **mean of the degradations** | all | no | " + " | ".join(
            f"**{np.mean([r['acc'][m] for r in degraded]):.3f}**" for m in models) + " |")
    (out / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_robustness(rob, out, plt):
    """One panel per degradation: accuracy vs. severity, solid = degraded, dashed = repaired."""
    rows = rob["rows"]
    names = list(dict.fromkeys(r["condition"] for r in rows if r["severity"]))
    clean = next((r["acc"] for r in rows if r["condition"] == "clean"), None)
    if not names or clean is None:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.4), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        for n, model in enumerate(clean):
            shift = 0.07 * (n - (len(clean) - 1) / 2)  # side by side, so equal curves stay visible
            for repaired in (False, True):
                pts = [(r["severity"], r["acc"][model]) for r in rows
                       if r["condition"] == name and r["repaired"] == repaired]
                x, y = zip((0, clean[model]), *sorted(pts))
                ax.plot(np.array(x) + shift, y, color=COLORS[model], lw=2, marker="o", ms=4, ls="--" if repaired else "-",
                        alpha=0.55 if repaired else 1, label=None if repaired else model)
        ax.set_title(name.replace("_", " "), fontsize=10)
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.25, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Severity")
    axes[0][0].set_ylabel("Validation accuracy")
    handles, names_ = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.4", ls="--", lw=2))
    fig.legend(handles, names_ + ["after the lecture filter"], ncols=5, loc="lower center",
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "robustness.png", dpi=150)
    plt.close(fig)


def plot_confusions(sources, out, plt, title="Validation"):
    for name, (classes, cm, acc) in sources.items():
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix, {name}, {title.lower()} (acc {acc:.3f}; colour = row-normalised)",
                     fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{name.replace('=', '')}.png", dpi=150)
        plt.close(fig)


def plot_curves(runs, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k, m in runs.items():
        color = COLORS[f"k={k}"]
        epochs = [h["epoch"] for h in m["history"]]
        for ax, key in zip(axes, ("loss", "acc")):
            ax.plot(epochs, [h[f"train_{key}"] for h in m["history"]], color=color, label=f"k={k} train")
            ax.plot(epochs, [h[f"val_{key}"] for h in m["history"]], color=color, ls="--", label=f"k={k} val")
            ax.axvline(m["best_epoch"], color=color, ls=":", alpha=0.5)
    for ax, key in zip(axes, ("Loss", "Accuracy")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.set_title(f"{key} (dotted line = selected epoch)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="write the tables even if the k runs come from different GPUs/precisions")
    args = ap.parse_args()

    runs_dir, out = resolve_runs_dir(args.runs), Path(args.out)
    runs = load_runs(runs_dir)
    classic = load_json(runs_dir / "classic" / "metrics.json")
    zeroshot, bench, rob = (load_json(runs_dir / f"{n}.json")
                            for n in ("zeroshot", "benchmark", "robustness"))
    if not runs and not classic:
        raise SystemExit(f"Nothing in {runs_dir}; run classic.py or train.py first.")
    warnings = check_same_hardware(runs, bench, args.allow_mixed) if runs else []
    out.mkdir(parents=True, exist_ok=True)

    sources = confusion_sources(runs, classic)
    write_top_confusions(sources, out)
    write_pipelines(runs, classic, zeroshot, out)
    if runs:
        write_comparison(runs, bench, out, warnings)
        write_per_class({**runs, **({"classic": classic} if classic else {})}, out)
    if classic:
        write_ablation(classic, runs_dir, out)
    if rob:
        write_robustness(rob, out)

    # raw numbers next to the tables, so the repo holds the evidence
    for name in [f"k{k}" for k in runs] + (["classic"] if classic else []):
        shutil.copy(runs_dir / name / "metrics.json", out / f"metrics_{name}.json")
        shutil.copy(runs_dir / name / "val_predictions.csv", out / f"val_predictions_{name}.csv")
    for name in ("zeroshot", "benchmark", "robustness"):
        if (runs_dir / f"{name}.json").exists():
            shutil.copy(runs_dir / f"{name}.json", out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_confusions(sources, out, plt)
    if runs:
        plot_curves(runs, out, plt)
    if rob:
        plot_robustness(rob, out, plt)

    for name in ("pipelines", "comparison", "classic_ablation", "robustness"):
        if (out / f"{name}.md").exists():
            print((out / f"{name}.md").read_text(encoding="utf-8"))
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
