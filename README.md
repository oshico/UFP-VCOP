# Human Action Recognition with VideoMAE — UCF101-10

VCOP 2026/27 (UFP). Effect of unfreezing the last *k* ∈ {0, 1, 2} Transformer blocks of
`MCG-NJU/videomae-base-finetuned-kinetics` on accuracy and compute cost.
**Current state: experiments finished on validation (seeds 42 and 1); final test evaluation ready to
run (`evaluate_test.py`).** The first version reached 100 % validation
accuracy for every k, which compares nothing. This version adds (1) a pipeline built only with the
techniques of the lectures, (2) a measurement of what the checkpoint knows before any training and
(3) a robustness evaluation with the image operations of the lectures. The test split is still
unused. Portuguese guide with the slide -> code map: `docs/GUIA.md`.

```
pyproject.toml         dependencies (uv.lock pins exact versions); mise.toml: Python, uv, tasks
configs/base.yaml      all experiment settings (fixed by the assignment + group decisions)
splits/                train.csv, validation.csv, test.csv provided by the teacher
vcop/data.py           split loading, leakage check, decoding, temporal sampling, preprocessing
vcop/classic/          lecture pipeline: segmentation.py, descriptors.py, features.py
vcop/degrade.py        degradations, repairs and probes used by the robustness evaluation
vcop/model.py          VideoMAE + Linear(768, 10), k-block unfreezing, optimiser groups
vcop/device.py         device choice (CUDA / XPU / CPU), precision, memory stats, run folder
vcop/utils.py          config overrides, seeding, environment info
check_env.py           validate a machine in seconds: backend, GPU, drivers, one training step
classic.py             hand-crafted features + SVM / Random Forest / ANN / k-NN (CPU)
zeroshot.py            VideoMAE with its original Kinetics head: accuracy before any training
robustness.py          all trained models on degraded / repaired / probe validation clips
visualize.py           step-by-step figure of the lecture pipeline; gallery of errors
tests/                 HOG, LBP, Otsu, morphology... against the worked examples of the slides
train.py               train on train, model selection on validation (test is never read)
evaluate_test.py       final evaluation on the test split, all seeds, run once -> results/test/
infer.py               top-3 predictions on sample videos (Kinetics head or trained head)
benchmark.py           GPU cost of one training step per k on synthetic batches (no dataset)
report.py              runs/<machine>/ -> results/: comparison table, confusion matrices, curves
scripts/get_ucf101.py  download UCF101 and extract the 10 classes (.sh = same, kept)
scripts/run_all.py     everything above, in order (.sh = same, kept)
notebooks/             colab_milestone2_v2.ipynb: revised Milestone 2 on Colab
                       colab_milestone2.ipynb: first version, kept with its original outputs
results/               tables, figures and raw metrics, seed 42 (committed); results/test/: final test
results_seed1/         the same for seed 1
```

## Setup

Supported: **Google Colab** and **Linux PCs** with an NVIDIA GPU (CUDA), an Intel Arc GPU (XPU) or
CPU only. `mise.toml` pins Python 3.12 (same as Colab) and uv; `uv.lock` pins every dependency,
with one PyTorch build per backend (all torch 2.16.0, so machines differ only by hardware).
Validate a machine before downloading data: `check_env.py` prints the backend, GPU, driver and
precision and runs a few training steps of VideoMAE-base on random tensors (no dataset, no
checkpoint download).

```bash
mise trust && mise install   # Python + uv; .venv is created and auto-activated in the repo
mise run setup <backend>     # cuda | xpu | cpu   (= uv sync --locked --extra <backend>)
mise run check               # python check_env.py   (must end with "OK  <backend> | <GPU> | <precision>")
mise run data                # python scripts/get_ucf101.py data   (~6.5 GB, resumes if interrupted)
```

| Target | Backend | System requirements (Arch Linux) | Precision | Install size |
|---|---|---|---|---|
| **Colab** (GPU runtime) | preinstalled | none, see below | fp16 + GradScaler on T4, bf16 on L4/A100 | - |
| **NVIDIA** (tested target: GTX 1650 Super) | `cuda` (CUDA 13.2) | `nvidia-open`, driver >= 580 (`nvidia-smi`); Turing (GTX 16xx, RTX 20xx) or newer | compute capability >= 8: bf16, else fp16 + GradScaler | ~6 GB |
| **Intel Arc** (tested target: B580) | `xpu` | `intel-compute-runtime` + `level-zero-loader`; kernel driver `xe` | bf16 if natively supported, else fp16 + GradScaler | ~8 GB |
| **CPU** only | `cpu` | none (tests, smoke runs, the lecture pipeline) | fp32 | ~1 GB |

`device: auto` in the config picks CUDA, then XPU, then CPU; force one with
`--set device=cuda|xpu|cpu`. A requested GPU that is not usable is an error with a hint (wrong
PyTorch build, or driver not visible), never a silent fall-back to CPU. Intel integrated graphics
older than Arc / Core Ultra (e.g. UHD 620) are not supported by PyTorch: use `cpu`.

**Colab (GPU runtime).** Use the preinstalled torch/transformers instead of syncing a second
copy (~3 GB); the versions actually used are logged in every `metrics.json`.
```bash
!git clone https://github.com/<group>/<repo>.git && cd <repo>
!pip install -q av
!python check_env.py
!python scripts/get_ucf101.py data
```
Keep the videos on the local Colab disk (`/content`), not read directly from Drive, which is
much slower. To skip re-downloading, archive `data/UCF-101` to Drive once and copy it back.

## Run

```bash
python infer.py --split validation --n 8              # 1. sanity check   (mise run sanity)
python train.py --set k=0 debug_per_class=4 epochs=2  # 2. smoke test     (mise run train k=0 debug_per_class=4 epochs=2)
python train.py --set k=0                             # 3. strategy A     (mise run train k=0)
python infer.py --split validation --n 8 --weights runs/<machine>/k0/best.pt
python -m pytest -q tests                             # 4. our descriptors vs. the slides
python classic.py                                     # 5. lecture pipeline (mise run classic)
python scripts/run_all.py                             # everything, including robustness + report
```
Any config key can be overridden with `--set key=value`. Each run writes to
`runs/<machine>/k<k>/`, where `<machine>` is the GPU name (e.g. `nvidia-geforce-gtx-1650-super`,
`intel-arc-b580`, `tesla-t4`) or `cpu-<model>` (config key `run_tag`; `--set run_tag=` gives the
old flat `runs/k<k>/`). Runs from different machines therefore never overwrite each other:
`best.pt` (only the trained weights: head + unfrozen blocks, a few KB for k=0) and
`metrics.json` (config, library versions, backend, GPU, precision, driver, total/trainable parameters, epochs run, best
epoch, training time and time per epoch, time spent waiting for data, peak GPU memory,
per-epoch history, validation per-class report and confusion matrix), plus
`val_predictions.csv` (true class, prediction and confidence of every validation video, for
the error analysis).

**Everything in one command** (same overrides apply to all three strategies, so `k` stays the
only variable; run all three on the same GPU type):
```bash
python scripts/run_all.py                   # real runs -> runs/<machine>/ and results/
python scripts/run_all.py epochs=10         # shorter, if the session time is limited
python scripts/run_all.py --runs runs_smoke --out results_smoke debug_per_class=4 epochs=2   # smoke test
```
It runs `train.py` for k=0,1,2, then `benchmark.py` (GPU cost per training step on random
tensors of the real input shape, with no video decoding) and `report.py`, which writes
`results/comparison.md`, `per_class.md`, `top_confusions.md`, `confusion_k*.png`, `curves.png`
and copies the raw `metrics.json`. The Colab version is `notebooks/colab_milestone2_v2.ipynb`.
`bash scripts/run_all.sh ...` (and `RUNS=... OUT=...`) still works and calls the Python script.
`report.py` refuses to compare k runs whose backend, GPU or precision differ (`--allow-mixed`
writes the tables anyway, with a warning on top).

Step 1 checks the preprocessing before any training: with the original Kinetics-400 head,
classes that also exist in Kinetics (playing guitar, playing violin, brushing teeth, push up)
should be predicted correctly. If they are not, the pipeline is wrong.

## Experimental protocol (preliminary)

| | Choice | Reason |
|---|---|---|
| Strategies | k=0: head only; k=1/2: head + last k blocks | Everything else frozen, including the pretrained pooling LayerNorm (`fc_norm`), so runs differ only by the k blocks |
| Temporal sampling | `dense`: 16 frames, stride 4, random start (train) / centre clip (eval) | Same temporal scale as Kinetics training of the checkpoint (tubelets pair consecutive sampled frames); `uniform` (whole video) is the alternative to compare on validation |
| Preprocessing | Eval: resize short side 224, centre crop 224, checkpoint mean/std | Identical to the checkpoint's `VideoMAEImageProcessor`, whose stats are read from the Hub |
| Augmentation | RandomResizedCrop (scale 0.7–1), horizontal flip, brightness/contrast/saturation ±20 %, same on all frames | Mild crops because Lipstick/EyeMakeup/BrushingTeeth differ by small face regions; no class depends on left/right; hue is not changed because lipstick and make-up depend on it |
| Optimiser | AdamW, lr 1e-3 (head) / 5e-5 (blocks), wd 0.05 (not on bias/LayerNorm) | One configuration for all k, so k remains the only variable |
| Schedule | 1 epoch linear warm-up + cosine, max 10 epochs, grad clip 1.0 | |
| Batch | 8, no accumulation | Fits a T4 in fp16 for k ≤ 2; Colab's 2 CPUs (video decoding) are the bottleneck |
| Selection | Lowest val loss, early stopping patience 3, min. decrease 0.01 | Val accuracy is saturated from epoch 1 and cannot choose an epoch (see below). Accuracy is still the metric reported |
| Precision | fp16 + GradScaler on T4 / GTX 1650 Super, bf16 on Ampere+ and Arc B580 | Recommended mixed precision; fp32 on CPU |
| Seed | 42 and 1 | GPU kernels are not fully deterministic |

These values are a starting point and may only be changed based on **validation** results.

## Methodological safeguards

- `test.csv` is only read for its file names, to assert that no UCF101 group (same actor and
  scene) appears in more than one split. Its videos are only loaded by `evaluate_test.py`.
- Class labels come from the UCF101 file names and the fixed class order in the config, so
  label ids are identical in every split and run.
- `blocks[len(blocks) - k:]` is used instead of `blocks[-k:]`, which would unfreeze the whole
  backbone when k=0.
- Frozen layers before the first trainable one build no autograd graph, so k=0 stores no
  backbone activations. Training cost therefore grows with k, as intended for the comparison.

## Lecture pipeline (`classic.py`)

Same videos, same 16 frames and same 224x224 crop as VideoMAE; everything else is hand-crafted:

grey + Gaussian 5x5 -> background (temporal median) -> |difference| -> max(15, Otsu) -> opening,
closing, hole filling, connected components -> descriptors -> classifier.

| Family | Values | Content |
|---|---|---|
| hog | 1764 | HOG of the frame (64x64, 8x8 cells, 16x16 blocks, 9 bins), mean over the clip |
| lbp | 1024 | LBP histograms in a 2x2 grid |
| color | 34 | HSV histograms, saturation used as mask of the hue |
| edges | 16 | Canny edge density in a 4x4 grid |
| shape | 36 | area, centroid, compactness, solidity, Euler number, PCA axis, Hu moments (mean, std) |
| motion | 56 | moving fraction in a 4x4 grid; DFT over time of area and centroid (repetition rate) |
| motion_hog | 1764 | HOG of the accumulated motion image |

Features, classifier and hyper-parameters are chosen by 5-fold cross-validation **inside train**,
with folds made of whole UCF101 groups. Validation only reports.

## Robustness evaluation (`robustness.py`)

The clean result is always reported first; this is an additional evaluation, not a harder dataset
chosen to get errors. No model is trained or selected on degraded clips, the severities were fixed
beforehand (gamma 3-4-5 and noise sigma 64 come from the slides), and every model receives exactly
the same pixels. Three questions:

1. **Does k matter when the input is not clean?** Noise, salt and pepper, low light, low contrast,
   blur, three severities each.
2. **Do the lecture filters help?** The same clips after Gaussian / median filter, histogram
   equalisation of V, contrast stretching or Laplacian sharpening.
3. **What does the model look at?** Static clip, shuffled frames, background only, foreground only,
   greyscale. The last two masks come from our segmentation, so their quality depends on it.

## Validation results (seeds 42 and 1)

199 videos, Intel Arc B580, bf16. Full tables in `results/` (seed 42) and `results_seed1/`.
Accuracy in %, seed 42 / seed 1:

| Model | Clean videos | Mean over the degraded videos |
|---|---|---|
| Lecture pipeline | 66.3 / 69.3 | 33.3 / 34.1 |
| VideoMAE without training (Kinetics head) | 91.5 (no random seed involved) | not measured |
| VideoMAE k=0 | 99.5 / 99.5 | 93.2 / 93.5 |
| VideoMAE k=1 | 100 / 99.5 | 94.0 / 93.7 |
| VideoMAE k=2 | 100 / 100 | 94.4 / 93.7 |

| Cost of one training step (synthetic batch) | k=0 | k=1 | k=2 |
|---|---|---|---|
| Time (ms) | 65 | 80 | 95 |
| Peak memory (GB) | 0.68 | 0.97 | 1.39 |

- **Why the first version was "too perfect".** The checkpoint already solves 91.5 % of the videos
  before any training; only the names of the classes had to be learned.
- **No clear effect of k on accuracy, a clear effect on cost.** k=2 costs about 45 % more time per
  step and twice the memory of k=0, for differences of at most one video on clean clips and about
  one point on degraded ones.
- **A difference that did not survive the second seed.** With strong salt and pepper, k=2 was the
  best with seed 42 (70.4 vs. 63.8 for k=0) and the worst with seed 1 (58.3 vs. 61.3).
- **Lecture filters.** The median filter repairs strong salt and pepper (up to 99.5 %); Laplacian
  sharpening after blur makes VideoMAE worse.
- **Little use of the order of the frames.** Shuffled clips still give 100 %. Background only
  (about 95 %) beats foreground only (about 70 %), which suggests the scene matters, but still parts
  of the person can remain in the "background", so this is not a proof.
- **Lecture pipeline.** It scores 100 % on train, so it overfits. It mostly confuses the face
  actions and Typing.

## Final evaluation on test (protocol fixed before running it)

- **Models:** k=0, 1, 2 and the lecture pipeline of seeds 42 and 1, as selected on validation (or by
  cross-validation), and VideoMAE without training. Clean clips only. Nothing is chosen afterwards.
- **Main metric:** accuracy, mean of the seeds, with a 95 % interval from a bootstrap of UCF101
  groups (clips of one group share actor and scene). Also macro-F1, precision/recall/F1 per class,
  confusion matrices, train/validation/test comparison and the list of failed videos.
- **Rule for claiming an effect of k:** the interval of the difference excludes 0 and the sign is
  the same in both seeds. Otherwise we report that no difference was found.

```bash
python evaluate_test.py --runs runs runs_seed1 --rehearsal   # validation only -> results_rehearsal/
python evaluate_test.py --runs runs runs_seed1               # test -> results/test/
```
Run it on the machine that holds `runs/` and `runs_seed1/`. Every model must first reproduce its
recorded validation accuracy, otherwise the script stops before reading the test. `protocol.json`
stores the hash of the weights; a second evaluation with other weights is refused.

**Test results:** not available yet.

## Milestone 2 — first version (validation only)

The numbers are generated, not typed: after the runs, `results/comparison.md` holds the
comparison table (trainable parameters, accuracy, macro-F1, training time, time per epoch,
peak GPU memory, epochs run, GPU), `results/per_class.md` the per-class precision/recall/F1,
`results/top_confusions.md` the most frequent class confusions, and `results/confusion_k*.png`
and `results/curves.png` the confusion matrices and learning curves.

First full run (seed 42, Colab T4; max 20 epochs, patience 5, selection by accuracy, no colour
augmentation; outputs in `notebooks/colab_milestone2.ipynb`):

| Metric | k=0 | k=1 | k=2 |
|---|---|---|---|
| Trainable parameters | 7,690 | 7,094,794 | 14,181,898 |
| Trainable (% of 86,234,890) | 0.01 | 8.23 | 16.45 |
| **Validation accuracy** | **1.0000** | **1.0000** | **1.0000** |
| Validation macro-F1 | 1.0000 | 1.0000 | 1.0000 |
| Validation loss | 0.0619 | 0.0033 | 0.0014 |
| Best epoch / epochs run | 2 / 7 | 8 / 13 | 12 / 17 |
| Training time (min) | 5.4 | 10.5 | 13.7 |
| Training time per epoch (s) | 46.0 | 48.4 | 48.5 |
| Time waiting for data (% of epoch) | 59 % | 47 % | 44 % |
| Synthetic step time (ms, no data loading) | 229.4 | 281.6 | 340.0 |
| Peak GPU memory (GB) | 0.76 | 0.99 | 1.41 |

What this run does and does not show:

- **Validation accuracy is saturated.** All strategies reach 100 % (at most one error in some
  epochs), already after the first epoch. Accuracy and macro-F1 therefore cannot rank k=0, 1, 2
  on this validation set, and the validation confusion matrices are diagonal. Only the
  validation loss still separates them (lower for larger k), which says the larger-k models are
  more confident, not that they classify more videos correctly. Whether k matters for accuracy
  can only be seen on the test split, which is reserved for the final evaluation.
- **Cost grows with k.** The synthetic GPU step costs +23 % (k=1) and +48 % (k=2) relative to
  k=0, and peak memory grows from 0.76 to 1.41 GB.
- **The total training time differences are mostly an artefact.** The best epoch is picked by
  accuracy, tied at 1.0 from the first epochs, and ties are broken by validation loss, which
  keeps decreasing by tiny amounts. This delays early stopping more for larger k (7, 13 and 17
  epochs), so 5.4 / 10.5 / 13.7 min mostly reflect the stopping rule. The fair comparison is the
  time per epoch (almost equal, because 44-59 % of each epoch is spent waiting for video
  decoding) and the synthetic step time (which does grow with k).

- **Why 100 %.** The checkpoint was already fine-tuned on Kinetics-400, which contains playing
  guitar, playing violin, brushing teeth and push up, plus close labels such as using computer,
  writing, applying cream and cutting/peeling food. In the sanity check of that notebook (8 videos of
  6 classes, before any training) five classes already got such a label; JumpingJack did not.
  `zeroshot.py` turns this observation into a number.

All values come from **validation**; nothing here was computed on the test split.

## Known problems and limitations

- **Small, saturated validation set.** 199 videos from 4 groups per class: one video is 0.5 pp
  of accuracy, and all strategies already score 100 %, so validation cannot tell them apart
  (see the results above). Two seeds were run: enough to discard an apparent difference, not
  enough to demonstrate a small one.
- **Stopping rule changed.** The first version selected by accuracy and broke ties by loss, so
  the number of epochs (7/13/17) depended on tiny loss differences. Now: lowest validation loss,
  ignoring decreases below 0.01. The same rule is applied to every k.
- **Segmentation assumes a still camera.** With camera motion the background model fails and the
  whole frame looks like foreground. People who barely move (Typing) leave an almost empty mask.
- **Hand-crafted features have no spatial alignment.** HOG is computed on the whole frame, so the
  same action in another position gives another vector.
- **Training time is not comparable by itself.** Early stopping makes the strategies run a
  different number of epochs, so compare *time per epoch* (and the synthetic benchmark), not the
  total.
- **Data loading hides the compute cost.** Colab has 2 CPUs and every epoch decodes the videos
  again, so the GPU can sit idle waiting for data. `metrics.json` records the time spent waiting
  (`data_wait_s`) and `benchmark.py` measures the GPU step without data loading; both are needed
  to read the cost of k correctly.
- **Peak memory** in `metrics.json` also includes the validation passes; the synthetic benchmark
  isolates the training step.
- **Hardware.** fp16 (T4) and bf16 (L4/A100) are not comparable; all three strategies must run in
  the same GPU type (`report.py` checks the backend, GPU and precision recorded in every
  `metrics.json`). GPU kernels are not fully deterministic, so repeated runs differ slightly.
- **One configuration for every k** (learning rates were not tuned per strategy), as the
  assignment asks; the blocks' learning rate (5e-5) may favour or hurt k=1,2 and is a candidate
  for a documented follow-up experiment, separate from the main one.
- **Frozen `fc_norm`.** The pretrained pooling LayerNorm stays frozen for all k (documented
  above), so "trainable" means head + the last k blocks only.
- **Temporal sampling** (`dense` vs `uniform`) was set from the checkpoint's training recipe and
  not yet compared on validation; this is the first complementary experiment to run.
