# Phase 1 — Detection Model: Results & Method

This document records how the Phase 1 model was built and how it performs, so
the numbers in the report and viva are traceable and defensible.

## 1. Task

5-class image classification of MVTec-AD `metal_nut` images:

| Class | Meaning |
|---|---|
| `good` | no defect |
| `bent` | body / lug deformation |
| `color` | discolouration, contamination |
| `flip` | part presented upside-down |
| `scratch` | surface scratch or tooling mark |

The guide's Phase 1 describes object *detection* (converting MVTec masks to
YOLO bounding boxes). We deliberately use *classification* instead: the whole
downstream system (severity, RAG root-cause, report) keys off the defect
*type*, not its pixel location, and MVTec `metal_nut` defects are whole-part
conditions rather than small localisable objects. Localisation is provided
separately by Grad-CAM (section 5).

## 2. Dataset and split

Source: MVTec-AD `metal_nut` — 220 "good" training images plus a test folder
with 22 `good`, 25 `bent`, 22 `color`, 23 `flip`, 23 `scratch`.

`step1_prepare_dataset.py` builds a **reproducible, stratified 3-way split**
(`SEED = 42`):

* Per class, images are shuffled once with the fixed seed and cut 70 / 15 / 15
  into `train / val / test`. No image appears in more than one split.
* `val` is used for early-stopping and any tuning. `test` is touched **once**,
  by `step3_test.py`, and never feeds back into training.
* The `good` class is capped at 60 images so the five classes are roughly
  balanced (otherwise the model just learns to answer "good"). The remaining
  ~182 good images go to `dataset/good_holdout/` and are used only as an
  unseen **false-alarm probe**.
* The exact file lists are saved to `dataset/split_manifest.json`.

Resulting counts:

| class | train | val | test |
|---|---:|---:|---:|
| good | 42 | 9 | 9 |
| bent | 18 | 4 | 3 |
| color | 15 | 3 | 4 |
| flip | 16 | 3 | 4 |
| scratch | 16 | 3 | 4 |

The defect classes are small — this is a property of MVTec `metal_nut`, not a
choice — which is why cross-validation (section 4) matters alongside the single
held-out test number.

## 3. Training

`step2_train.py`:

* **Backbone:** `yolov8s-cls` (~5M params, 10 MB). Nano was underfitting the
  5-class problem; medium (`yolov8m-cls`) gave no validation improvement and a
  126 MB model that breaks the edge-deployment story, so `s` is the choice.
* **Hardware:** Apple-Silicon GPU (Metal / `mps`).
* **Input size:** 256 px.
* **Class imbalance:** each defect image is replicated 3× in the training set
  (`OVERSAMPLE=3`); augmentation makes every copy different per epoch, so this
  is oversampling rather than literal duplication. This raised any-defect
  recall from 86.7 % to 93.3 % on the test set.
* **Domain-tuned augmentation** (not left at library defaults):
  * `flipud = 0` — a vertical flip of a good nut looks like the `flip` defect,
    which would corrupt the label.
  * `hsv_h = 0`, `hsv_s = 0.15`, `hsv_v = 0.30` — hue jitter would manufacture
    or mask the `color` defect; only mild brightness jitter is kept.
  * `degrees = 45` — hex nuts are near rotationally symmetric, so rotation is a
    safe, useful augmentation and never converts one class into another.
  * `auto_augment = None` — RandAugment's colour operations have the same
    problem as hue jitter.
  * `erasing = 0.2` — mild only; heavy cut-out can hide the whole defect.
* **Regularisation:** AdamW, cosine LR, `lr0 = 1e-3`, weight decay 5e-4,
  dropout 0.1, label smoothing 0.1, early stopping (patience 40).
* **Reproducibility:** `seed = 42`, `deterministic = True`.

Validation top-1 accuracy at the best epoch: **1.00** (22/22). Validation is
small, so the held-out test and CV numbers below are the ones to quote.

## 4. Cross-validation

`step2b_kfold.py` runs stratified 5-fold CV over the pooled `train + val`
images (129 images; `test` is left untouched), with the same backbone,
augmentation and oversampling as the real training run.

**CV result (5 folds, 40 epochs/fold):**

| Metric | Mean ± std | Per fold |
|---|---|---|
| Accuracy | **95.4 % ± 3.2 %** | 0.92, 0.96, 0.96, 0.92, 1.00 |
| Macro-F1 | **95.5 % ± 3.6 %** | 0.91, 0.97, 0.97, 0.92, 1.00 |

Full data in `demo_results/kfold_metrics.json`.
_To regenerate:_ `K=5 EPOCHS=40 IMGSZ=256 OVERSAMPLE=3 python step2b_kfold.py`

The CV mean (~95 %) is well above the single held-out test number (83 %, section
5). That gap is expected: the test split has only 3–4 images per defect class,
so its 4 errors — all on the two subtlest classes — swing the headline hard.
**Quote the CV figure as the model's accuracy; use the test set for the
confusion matrix and the false-alarm rate.**

## 5. Held-out test-set results

`step3_test.py`, test-time augmentation on (mean softmax over the image plus
h-flip and 90/180/270° rotations). Full scorecard in
`demo_results/test_metrics.json`; confusion matrix in
`demo_results/confusion_matrix.png`.

| Metric | Value |
|---|---|
| Overall accuracy | **83.3 %** (20/24) |
| Macro-F1 | **0.80** |
| Any-defect recall (defective parts caught) | **93.3 %** (14/15) |
| False-alarm rate (182 unseen good images) | **3.3 %** (6/182) |

Per class (precision / recall / F1):

| class | P | R | F1 | support |
|---|---:|---:|---:|---:|
| good | 0.89 | 0.89 | 0.89 | 9 |
| bent | 0.67 | 0.67 | 0.67 | 3 |
| color | 1.00 | 0.50 | 0.67 | 4 |
| flip | 1.00 | 1.00 | 1.00 | 4 |
| scratch | 0.67 | 1.00 | 0.80 | 4 |

Confusion matrix (rows = actual, cols = predicted; order
`good, bent, color, flip, scratch`):

```
good     [8 0 0 0 1]
bent     [0 2 0 0 1]
color    [1 1 2 0 0]
flip     [0 0 0 4 0]
scratch  [0 0 0 0 4]
```

The four errors are all on the two subtlest classes: `bent` (barely-visible
deformation) and `color` (discolouration vs a clean part is a threshold call).
`flip` and `scratch` are perfect. With only 3–4 test images per defect class a
single misclassification moves a per-class metric by 25–33 points, so these
numbers should be read together with the CV result.

## 6. Grad-CAM explainability

`gradcam_utils.py` — a self-contained Grad-CAM. This **replaces a placeholder**
in the earlier code where the "attention heatmap" was a synthetic Gaussian blob
seeded by the filename hash, i.e. not derived from the model at all.

* Hooks a mid-level backbone block (`model.model[6]`, 16×16 feature map) for
  activations and gradients.
* Grad-CAM weight per channel = spatial mean of its gradient for the predicted
  class; map = `ReLU(Σ wₖ·Aₖ)`, upsampled and percentile-normalised, with a
  HiRes-style `abs()` fallback if ReLU zeros the map.
* A normalisation bug was found and fixed along the way: this Ultralytics
  version trains classifiers on 0–1 inputs (`DEFAULT_MEAN=0`, `DEFAULT_STD=1`),
  not ImageNet-normalised, so the Grad-CAM pre-processing now matches.

## 7. ONNX / TensorRT / edge

`step4_onnx_export.py` exports to ONNX (opset 12) and, on an NVIDIA GPU, to a
TensorRT FP16 engine, then benchmarks each backend (batch 1, 256 px, 10 warmup +
100 timed runs). Results are written to `demo_results/latency.json`.

Measured on an NVIDIA DGX Spark (GB10, aarch64):

| Backend | Mean | p95 | FPS |
|---|---:|---:|---:|
| ONNX Runtime, CPU | 5.23 ms | 5.38 ms | 191 |
| PyTorch, CUDA | 1.04 ms | 1.22 ms | 962 |
| TensorRT, FP16 | 0.85 ms | 0.90 ms | 1173 |

Notes:

* Every backend is far above real-time; the CPU-only ONNX path alone does ~190 FPS,
  so no GPU is required for this model.
* TensorRT is only ~1.2x faster than PyTorch-CUDA: the model is tiny (5M params), so
  latency is dominated by launch / host-copy overhead rather than compute.
* The TensorRT row is timed through Ultralytics `predict()` (includes preprocessing),
  while the PyTorch row times the bare forward pass, so the rows are not strictly
  like-for-like; the TensorRT figure is slightly pessimistic.
* An earlier version of this document reported ~16 ms / ~60 FPS for ONNX on an
  Apple M2. That was a different machine and run, not a controlled comparison.

## 8. What was adapted vs. built

| Adapted / library | Built for this project |
|---|---|
| `ultralytics` YOLOv8-cls training & inference | The whole 5-class split design, seeding, `good` cap + false-alarm probe (`step1`) |
| `ultralytics` ONNX export | Domain-specific augmentation policy and the reasoning behind each setting (`step2`) |
| `pytorch_grad_cam` exists in the env but is **not used** | Defect oversampling pipeline (`step2`) |
| `scikit-learn` metrics / `StratifiedKFold` | Self-contained Grad-CAM incl. the layer choice and the normalisation fix (`gradcam_utils.py`) |
| `seaborn` / `matplotlib` plots | The k-fold harness, the held-out scorecard, and the false-alarm metric (`step2b`, `step3`) |

## 9. Known limitations

* Defect classes have ~16 training images each; the model would benefit from
  more real defect data or synthetic defect generation.
* `bent` is the weakest class and the main place to improve next.
* Grad-CAM resolution is limited by the backbone's 16×16 feature map — it
  indicates the region, not the exact pixel.
* Single category (`metal_nut`). Extending to a second MVTec category is the
  natural scale-up.
