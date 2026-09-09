"""
STEP 3 — Evaluate the trained model on the HELD-OUT test split
Run after step2_train.py.

This is the honest scorecard for the viva:

* Per-class precision / recall / F1 and a confusion matrix on `dataset/test/`,
  which the training run never saw and which was never used for tuning.
* Overall accuracy and macro-F1 (macro-F1 matters more than accuracy here
  because the classes are small and roughly balanced).
* A separate "false-alarm rate" on `dataset/good_holdout/` — 182 good images
  the model has never seen — i.e. how often it cries defect on a good part.
* Optional test-time augmentation (TTA): average the softmax over the image
  plus a few label-preserving transforms.  On by default; disable with
  `TTA=0 python step3_test.py`.

Outputs (in demo_results/):
    test_metrics.json      machine-readable scorecard
    confusion_matrix.png
    test_results.png       visual grid of predictions
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from ultralytics import YOLO

CLASSES = ["good", "bent", "color", "flip", "scratch"]
USE_TTA = os.getenv("TTA", "1") != "0"

print("=" * 60)
print("  AnomalyLens+ — Held-out Test Evaluation")
print("=" * 60)

cfg = json.loads(Path("model_path.json").read_text())
model_path = cfg["model_path"]
print(f"  model : {model_path}")
print(f"  TTA   : {'on' if USE_TTA else 'off'}\n")
model = YOLO(model_path)
name_to_idx = {v: k for k, v in model.names.items()}


def predict_probs(pil_img):
    """Return a softmax vector aligned to model.names ordering."""
    views = [pil_img]
    if USE_TTA:
        views += [
            pil_img.transpose(Image.FLIP_LEFT_RIGHT),
            pil_img.rotate(90, expand=False),
            pil_img.rotate(-90, expand=False),
            pil_img.rotate(180, expand=False),
        ]
    acc = None
    for v in views:
        r = model.predict(v, verbose=False)[0]
        p = r.probs.data.cpu().numpy()
        acc = p if acc is None else acc + p
    return acc / len(views)


def evaluate_dir(root, expected=None):
    """Predict every image under root/<class>/. Returns (y_true, y_pred, paths)."""
    y_true, y_pred, paths = [], [], []
    subdirs = [d for d in sorted(Path(root).iterdir()) if d.is_dir()]
    for d in subdirs:
        cls = expected or d.name
        for img_path in sorted(d.glob("*.png")):
            probs = predict_probs(Image.open(img_path).convert("RGB"))
            pred_idx = int(np.argmax(probs))
            y_true.append(cls)
            y_pred.append(model.names[pred_idx])
            paths.append(img_path)
    return y_true, y_pred, paths


# ── Main test split ────────────────────────────────────────────────────────
y_true, y_pred, paths = evaluate_dir("./dataset/test")

acc = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
report = classification_report(y_true, y_pred, labels=CLASSES,
                               zero_division=0, output_dict=True)
report_txt = classification_report(y_true, y_pred, labels=CLASSES, zero_division=0)

# binary view: good vs any-defect (this is the QC "did we catch the bad part" number)
bin_true = ["good" if t == "good" else "defect" for t in y_true]
bin_pred = ["good" if p == "good" else "defect" for p in y_pred]
defect_recall = (
    sum(1 for t, p in zip(bin_true, bin_pred) if t == "defect" and p == "defect")
    / max(1, bin_true.count("defect"))
)

print(report_txt)
print(f"  overall accuracy      : {acc:.3f}")
print(f"  macro-F1              : {macro_f1:.3f}")
print(f"  defect recall (any)   : {defect_recall:.3f}  "
      f"(fraction of defective parts caught)\n")

# ── Confusion matrix ───────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Test confusion matrix  ·  acc={acc:.2f}  macro-F1={macro_f1:.2f}")
plt.tight_layout()
Path("./demo_results").mkdir(exist_ok=True)
plt.savefig("./demo_results/confusion_matrix.png", dpi=150)
plt.close()

# ── False-alarm rate on unseen good images ─────────────────────────────────
false_alarm = None
holdout = Path("./dataset/good_holdout/good")
if holdout.exists():
    hy_true, hy_pred, _ = evaluate_dir("./dataset/good_holdout", expected="good")
    false_alarm = sum(1 for p in hy_pred if p != "good") / max(1, len(hy_pred))
    print(f"  false-alarm rate      : {false_alarm:.3f}  "
          f"({sum(1 for p in hy_pred if p != 'good')}/{len(hy_pred)} unseen good "
          f"images flagged as defective)\n")

# ── Visual grid ────────────────────────────────────────────────────────────
n = len(paths)
cols = 4
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
axes = np.array(axes).reshape(-1)
for ax, path, t, p in zip(axes, paths, y_true, y_pred):
    ax.imshow(Image.open(path).convert("RGB"))
    ax.set_xticks([]); ax.set_yticks([])
    ok = t == p
    for s in ax.spines.values():
        s.set_edgecolor("#22CC66" if ok else "#EF4444"); s.set_linewidth(3)
    ax.set_title(f"true: {t}\npred: {p}", color="#22CC66" if ok else "#EF4444",
                 fontsize=9, fontweight="bold")
for ax in axes[n:]:
    ax.set_visible(False)
fig.suptitle("AnomalyLens+ — Held-out test predictions", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig("./demo_results/test_results.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Persist scorecard ──────────────────────────────────────────────────────
scorecard = {
    "model_path": model_path,
    "backbone": cfg.get("backbone"),
    "tta": USE_TTA,
    "n_test_images": n,
    "accuracy": round(acc, 4),
    "macro_f1": round(macro_f1, 4),
    "defect_recall_any": round(defect_recall, 4),
    "false_alarm_rate": round(false_alarm, 4) if false_alarm is not None else None,
    "per_class": {c: {k: round(report[c][k], 4)
                      for k in ("precision", "recall", "f1-score", "support")}
                  for c in CLASSES},
    "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
}
Path("./demo_results/test_metrics.json").write_text(json.dumps(scorecard, indent=2))

print("  saved → demo_results/test_metrics.json")
print("  saved → demo_results/confusion_matrix.png")
print("  saved → demo_results/test_results.png")
print("\n➡️  Next: python step4_onnx_export.py")
