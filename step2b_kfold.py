"""
STEP 2b (optional) — Stratified k-fold cross-validation
Run any time after step1.  Independent of step2/step3.

Why this exists
---------------
`dataset/test/` has only ~24 images, so a single test number is noisy — one
image either way swings accuracy by ~4 points.  K-fold CV on the pooled
train+val images gives a mean ± std you can actually defend: "5-class macro-F1
0.9x ± 0.0x across 5 folds".  The held-out `dataset/test/` split is deliberately
NOT touched here, so step3 stays an honest final check.

Usage
-----
    python step2b_kfold.py                 # 5 folds, 60 epochs each
    K=5 EPOCHS=80 MODEL=yolov8s-cls.pt python step2b_kfold.py
"""

import json
import os
import shutil
import statistics
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO

CLASSES    = ["good", "bent", "color", "flip", "scratch"]
K          = int(os.getenv("K", "5"))
EPOCHS     = int(os.getenv("EPOCHS", "60"))
MODEL      = os.getenv("MODEL", "yolov8s-cls.pt")
IMGSZ      = int(os.getenv("IMGSZ", "256"))
OVERSAMPLE = int(os.getenv("OVERSAMPLE", "3"))   # match step2_train.py
SEED       = 42
WORK    = Path("./runs/kfold")
DEVICE  = "mps" if torch.backends.mps.is_available() else \
          (0 if torch.cuda.is_available() else "cpu")

AUG = dict(hsv_h=0.0, hsv_s=0.15, hsv_v=0.30, degrees=45.0, translate=0.10,
           scale=0.40, fliplr=0.5, flipud=0.0, erasing=0.2, auto_augment=None,
           optimizer="AdamW", lr0=1e-3, lrf=0.01, cos_lr=True, weight_decay=5e-4,
           dropout=0.1, label_smoothing=0.1, warmup_epochs=5)

print("=" * 60)
print(f"  AnomalyLens+ — {K}-fold CV  ({MODEL}, {EPOCHS} epochs/fold, {DEVICE})")
print("=" * 60)

# pool train+val (NOT test)
paths, labels = [], []
for split in ("train", "val"):
    for cls in CLASSES:
        for p in sorted(Path(f"./dataset/{split}/{cls}").glob("*.png")):
            paths.append(p); labels.append(cls)
paths = np.array(paths); labels = np.array(labels)
print(f"  pooled images: {len(paths)}\n")

skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
fold_acc, fold_f1 = [], []

for fold, (tr_idx, va_idx) in enumerate(skf.split(paths, labels)):
    fdir = WORK / f"fold{fold}"
    if fdir.exists():
        shutil.rmtree(fdir)
    for split, idx in (("train", tr_idx), ("val", va_idx)):
        for cls in CLASSES:
            (fdir / "data" / split / cls).mkdir(parents=True, exist_ok=True)
        for i in idx:
            cls = labels[i]
            reps = OVERSAMPLE if (split == "train" and cls != "good") else 1
            for r in range(reps):
                tag = "" if r == 0 else f"_os{r}"
                shutil.copyfile(paths[i],
                                fdir / "data" / split / cls / f"{paths[i].stem}{tag}.png")

    model = YOLO(MODEL)
    res = model.train(data=str(fdir / "data"), epochs=EPOCHS, imgsz=IMGSZ, batch=16,
                      device=DEVICE, seed=SEED, deterministic=True, verbose=False,
                      project=str(fdir), name="run", exist_ok=True, patience=25, **AUG)

    best = YOLO(str(Path(res.save_dir) / "weights" / "best.pt"))
    y_true, y_pred = [], []
    for i in va_idx:
        r = best.predict(str(paths[i]), verbose=False)[0]
        y_true.append(labels[i])
        y_pred.append(best.names[int(r.probs.top1)])
    a = accuracy_score(y_true, y_pred)
    f = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    fold_acc.append(a); fold_f1.append(f)
    print(f"  fold {fold}:  acc={a:.3f}  macro-F1={f:.3f}")

def ms(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)

acc_m, acc_s = ms(fold_acc)
f1_m, f1_s = ms(fold_f1)
print("\n" + "-" * 60)
print(f"  CV accuracy : {acc_m:.3f} ± {acc_s:.3f}")
print(f"  CV macro-F1 : {f1_m:.3f} ± {f1_s:.3f}")

out = {"k": K, "epochs": EPOCHS, "model": MODEL,
       "fold_accuracy": [round(x, 4) for x in fold_acc],
       "fold_macro_f1": [round(x, 4) for x in fold_f1],
       "cv_accuracy_mean": round(acc_m, 4), "cv_accuracy_std": round(acc_s, 4),
       "cv_macro_f1_mean": round(f1_m, 4), "cv_macro_f1_std": round(f1_s, 4)}
Path("./demo_results").mkdir(exist_ok=True)
Path("./demo_results/kfold_metrics.json").write_text(json.dumps(out, indent=2))
print("  saved → demo_results/kfold_metrics.json")
