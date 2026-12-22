#!/usr/bin/env bash
# Milestone 2 (revised): lecture pipeline, VideoMAE k=0,1,2 with the SAME config, robustness, report.
#
#   bash scripts/run_all.sh                        # real runs  -> runs/, results/
#   bash scripts/run_all.sh epochs=5               # shared override (same for every k)
#   RUNS=runs_smoke OUT=results_smoke bash scripts/run_all.sh debug_per_class=4 epochs=2
#
# Run the three strategies on the SAME GPU type: fp16 (T4) vs bf16 (L4/A100) and different
# memory/speed would otherwise be confounded with k. The test split is never evaluated.
set -euo pipefail
RUNS=${RUNS:-runs}
OUT=${OUT:-results}
EXTRA=(${@+"$@"})
opts() { echo "--set" "$@" ${EXTRA[@]+"${EXTRA[@]}"}; }

echo "=== lecture pipeline: segmentation + descriptors + classic ML ==="
python classic.py $(opts output_dir="$RUNS")
for seg in frame_diff average; do
  python classic.py $(opts output_dir="$RUNS/seg_$seg" segmentation=$seg)
done

echo "=== VideoMAE before any training (Kinetics head) ==="
python zeroshot.py $(opts output_dir="$RUNS")

for k in 0 1 2; do
  echo "=== VideoMAE, strategy k=$k ==="
  python train.py $(opts k=$k output_dir="$RUNS")
done

echo "=== GPU cost benchmark ==="
python benchmark.py $(opts output_dir="$RUNS")

echo "=== robustness on degraded validation clips ==="
python robustness.py $(opts output_dir="$RUNS")

echo "=== report ==="
python report.py --runs "$RUNS" --out "$OUT"
python visualize.py steps --out "$OUT"
for run in classic k0 k1 k2; do python visualize.py errors --run "$RUNS/$run" --out "$OUT"; done
