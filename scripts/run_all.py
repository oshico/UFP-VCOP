"""Milestone 2 (revised): lecture pipeline, VideoMAE k=0,1,2 with the SAME config, robustness, report.

    python scripts/run_all.py                          # real runs -> runs/<machine>/, results/
    python scripts/run_all.py epochs=5                 # shared override (same for every k)
    python scripts/run_all.py --runs runs_smoke --out results_smoke debug_per_class=4 epochs=2

Works on Linux, Windows, macOS and Colab. <machine> is the GPU name (or cpu-<model>), from
`run_tag` in configs/base.yaml, so runs from different machines never mix. Run the three
strategies on the SAME GPU type: fp16 (T4, GTX 16xx) vs bf16 (Ampere+, Arc, recent AMD) and
different memory/speed would otherwise be confounded with k; report.py refuses mixed runs.
The test split is never evaluated.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.environ.get("RUNS", "runs"), help="output_dir (env RUNS)")
    ap.add_argument("--out", default=os.environ.get("OUT", "results"), help="report folder (env OUT)")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides shared by every step")
    args = ap.parse_args()

    from vcop.device import run_root, select
    from vcop.utils import load_config
    cfg = load_config(ROOT / args.config, [*args.overrides, f"output_dir={args.runs}"])
    device = select(cfg["device"])  # fail now, not after the CPU-only steps, if the GPU is missing
    runs = run_root(cfg, device)
    print(f"Runs -> {runs}   report -> {args.out}")

    def step(title, script, *extra, overrides=()):
        print(f"=== {title} ===", flush=True)
        cmd = [sys.executable, script, *extra]
        if overrides is not None:
            # the machine folder is fixed here, so every step writes to the same place
            cmd += ["--config", args.config, "--set", *args.overrides,
                    f"output_dir={runs}", "run_tag=", *overrides]
        subprocess.run(cmd, cwd=ROOT, check=True)

    step("lecture pipeline: segmentation + descriptors + classic ML", "classic.py")
    for seg in ("frame_diff", "average"):
        step(f"lecture pipeline, segmentation={seg}", "classic.py",
             overrides=[f"output_dir={runs / f'seg_{seg}'}", f"segmentation={seg}"])
    step("VideoMAE before any training (Kinetics head)", "zeroshot.py")
    for k in (0, 1, 2):
        step(f"VideoMAE, strategy k={k}", "train.py", overrides=[f"k={k}"])
    step("GPU cost benchmark", "benchmark.py")
    step("robustness on degraded validation clips", "robustness.py")
    step("report", "report.py", "--runs", str(runs), "--out", args.out, overrides=None)
    step("figure: lecture pipeline steps", "visualize.py", "steps", "--out", args.out)
    for run in ("classic", "k0", "k1", "k2"):
        step(f"figure: errors of {run}", "visualize.py", "errors", "--run", str(runs / run),
             "--out", args.out)


if __name__ == "__main__":
    main()
