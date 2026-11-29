"""
STEP 2 — Train the YOLOv8 defect classifier (5 classes)
Classes: good / bent / color / flip / scratch

Run AFTER step1_prepare_dataset.py.

Notes on the choices here (all defensible in the viva):

* Backbone: yolov8s-cls (small) rather than nano.  ~6M params, still trivially
  ONNX-exportable and fast on CPU, but noticeably more accurate on a tiny
  dataset than nano.  Override with  MODEL=yolov8n-cls.pt python step2_train.py
* Device: CUDA (e.g. DGX Spark) > Apple MPS > CPU; override with DEVICE=...
* Augmentation is tuned for THIS domain, not left at defaults:
    - flipud = 0.0        a "flip" defect *is* an upside-down nut; never
                          vertically flip, it would corrupt the good/flip label.
    - hsv_h  = 0.0        a "color" defect *is* a hue shift; augmenting hue
      hsv_s  = 0.15       would manufacture / mask that class.  Keep only mild
      hsv_v  = 0.30       brightness jitter for lighting robustness.
    - degrees = 45        hex nuts are near rotationally symmetric; rotation is
                          a safe, useful augmentation and rotation never turns
                          a good nut into any defect class.
    - auto_augment = None RandAugment does aggressive colour ops -> same problem
                          as hsv above.
    - erasing = 0.2       mild only; heavy cutout can hide the whole defect.
* cos_lr + AdamW + dropout 0.1 + label smoothing: standard small-data
  regularisation.
* A fixed seed makes the run reproducible.
"""

import json
import os
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

MODEL      = os.getenv("MODEL", "yolov8s-cls.pt")
EPOCHS     = int(os.getenv("EPOCHS", "120"))
IMGSZ      = int(os.getenv("IMGSZ", "256"))
BATCH      = int(os.getenv("BATCH", "16"))
OVERSAMPLE = int(os.getenv("OVERSAMPLE", "3"))   # defect-class replication factor
SEED       = 42
RUN        = "anomalylens_metalnut_5cls"
CLASSES    = ["good", "bent", "color", "flip", "scratch"]

from device_utils import pick_device
DEVICE = pick_device()


def build_train_dir():
    """
    Return a path to use as the training-data root.

    MVTec metal_nut is imbalanced (42 good vs ~16 of each defect in train).
    Left alone, the model biases toward "good" and defect recall suffers
    (bent especially).  We copy `dataset/` to `dataset_balanced/` and
    replicate every defect image OVERSAMPLE times; augmentation makes each
    copy different per epoch, so this is oversampling, not literal duplication
    at train time.  `val/` and `test/` are copied through untouched.
    Set OVERSAMPLE=1 to disable.
    """
    if OVERSAMPLE <= 1:
        return "./dataset"
    out = Path("./dataset_balanced")
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            dst_dir = out / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            reps = OVERSAMPLE if (split == "train" and cls != "good") else 1
            for img in sorted(Path(f"./dataset/{split}/{cls}").glob("*.png")):
                for r in range(reps):
                    tag = "" if r == 0 else f"_os{r}"
                    shutil.copyfile(img, dst_dir / f"{img.stem}{tag}.png")
    print(f"  oversampled defects x{OVERSAMPLE} -> {out}")
    return str(out)

print("=" * 60)
print("  AnomalyLens+ — YOLOv8 Training (5-class classifier)")
print("=" * 60)

if not Path("./dataset/train").exists():
    raise SystemExit("❌ Dataset not found. Run step1_prepare_dataset.py first.")

print(f"  Model : {MODEL}")
print(f"  Device: {DEVICE}")
print(f"  Epochs: {EPOCHS}   imgsz: {IMGSZ}   batch: {BATCH}\n")

data_root = build_train_dir()
model = YOLO(MODEL)

results = model.train(
    data      = data_root,
    epochs    = EPOCHS,
    imgsz     = IMGSZ,
    batch     = BATCH,
    device    = DEVICE,
    seed      = SEED,
    deterministic = True,
    project   = "./runs",
    name      = RUN,
    exist_ok  = True,
    patience  = 40,
    verbose   = True,

    # optimiser / schedule
    optimizer     = "AdamW",
    lr0           = 1e-3,
    lrf           = 0.01,
    cos_lr        = True,
    weight_decay  = 5e-4,
    dropout       = 0.1,
    label_smoothing = 0.1,
    warmup_epochs = 5,

    # domain-tuned augmentation (see module docstring for the reasoning)
    hsv_h    = 0.0,
    hsv_s    = 0.15,
    hsv_v    = 0.30,
    degrees  = 45.0,
    translate = 0.10,
    scale    = 0.40,
    fliplr   = 0.5,
    flipud   = 0.0,
    erasing  = 0.2,
    auto_augment = None,
)

print("\n" + "=" * 60)
print("  ✅ Training complete")
print("=" * 60)

metrics = results.results_dict
print(f"  val top-1 accuracy : {metrics.get('metrics/accuracy_top1', 0):.3f}")

best_pt = Path(results.save_dir) / "weights" / "best.pt"
best_pt = best_pt.resolve()

cfg = {}
if Path("model_path.json").exists():
    cfg = json.loads(Path("model_path.json").read_text())
cfg["model_path"] = os.path.relpath(best_pt)   # relative -> portable across machines
cfg["classes"]    = ["good", "bent", "color", "flip", "scratch"]
cfg["imgsz"]      = IMGSZ
cfg["backbone"]   = MODEL
Path("model_path.json").write_text(json.dumps(cfg, indent=2))

print(f"  best weights       : {best_pt}")
print("\n➡️  Next: python step3_test.py   (held-out test-set evaluation)")
print("➡️  Optional: python step2b_kfold.py   (k-fold CV for a stable estimate)")
