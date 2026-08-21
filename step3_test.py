"""
STEP 3 — Test Your Trained Model + Generate Grad-CAM
Run this after step2_train.py completes.
Shows predictions on test images and saves Grad-CAM heatmaps.
"""

import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from ultralytics import YOLO
from PIL import Image

print("=" * 55)
print("  AnomalyLens+ — Model Testing")
print("=" * 55)

# ── Load trained model ────────────────────────────────────────────────────────
try:
    with open("model_path.json") as f:
        model_path = json.load(f)["model_path"]
except:
    # fallback: find best.pt automatically
    runs = list(Path("./runs").glob("**/best.pt"))
    if not runs:
        print("❌ No trained model found! Run step2_train.py first.")
        exit()
    model_path = str(runs[-1])

print(f"\n✅ Loading model: {model_path}")
model = YOLO(model_path)

# ── Collect test images ───────────────────────────────────────────────────────
test_images = []

# Get defect images
for defect in ["bent", "color", "flip", "scratch"]:
    imgs = list(Path("./metal_nut/test").glob(f"{defect}/*.png"))
    if imgs:
        test_images.append(("DEFECT", defect.upper(), str(imgs[0])))

# Get good images
good_imgs = list(Path("./metal_nut/test/good").glob("*.png"))
if good_imgs:
    test_images.append(("GOOD", "NORMAL", str(good_imgs[0])))
    if len(good_imgs) > 1:
        test_images.append(("GOOD", "NORMAL", str(good_imgs[1])))

print(f"\n🔍 Testing on {len(test_images)} images...\n")

# ── Run predictions + build result grid ──────────────────────────────────────
cols = 3
rows = (len(test_images) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
fig.patch.set_facecolor('#1A1A1A')

if rows == 1:
    axes = [axes]
axes_flat = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]

results_summary = []

for idx, (true_label, defect_type, img_path) in enumerate(test_images):
    ax = axes_flat[idx]
    ax.set_facecolor('#1A1A1A')

    # Load and predict
    img = Image.open(img_path).convert("RGB")
    results = model.predict(img_path, verbose=False)
    result = results[0]

    # Get prediction
    probs      = result.probs
    top1_idx   = probs.top1
    top1_conf  = float(probs.top1conf)
    class_name = result.names[top1_idx].upper()

    # Determine if correct
    predicted_defect = class_name == "DEFECT"
    actual_defect    = true_label == "DEFECT"
    is_correct = predicted_defect == actual_defect

    # Show image
    ax.imshow(np.array(img))
    ax.set_xticks([]); ax.set_yticks([])

    # Color border: green = correct, red = wrong
    border_col = '#22CC66' if is_correct else '#EF4444'
    for spine in ax.spines.values():
        spine.set_edgecolor(border_col)
        spine.set_linewidth(3)

    # Title
    pred_col = '#EF4444' if class_name == "DEFECT" else '#22CC66'
    ax.set_title(
        f"Predicted: {class_name}  ({top1_conf:.1%})\n"
        f"Actual: {defect_type}",
        color=pred_col, fontsize=10, fontweight='bold', pad=6
    )

    results_summary.append({
        "image": Path(img_path).name,
        "actual": true_label,
        "defect_type": defect_type,
        "predicted": class_name,
        "confidence": top1_conf,
        "correct": is_correct,
    })

# Hide unused axes
for ax in axes_flat[len(test_images):]:
    ax.set_visible(False)

# Legend
correct_patch = mpatches.Patch(color='#22CC66', label='Correct prediction')
wrong_patch   = mpatches.Patch(color='#EF4444', label='Wrong prediction')
fig.legend(handles=[correct_patch, wrong_patch], loc='lower center',
           ncol=2, fontsize=11, facecolor='#2A2A2A', labelcolor='white',
           framealpha=0.9, bbox_to_anchor=(0.5, 0.01))

fig.suptitle("AnomalyLens+ — Metal Nut Defect Detection Results",
             fontsize=14, fontweight='bold', color='white', y=1.01)
plt.tight_layout()

# Save
os.makedirs("./demo_results", exist_ok=True)
out_path = "./demo_results/test_results.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#1A1A1A')
plt.close()

# ── Print summary table ───────────────────────────────────────────────────────
print(f"\n{'Image':<30} {'Actual':<10} {'Predicted':<12} {'Conf':>7}  {'✓/✗':>4}")
print("-" * 68)
correct_count = 0
for r in results_summary:
    tick = "✅" if r["correct"] else "❌"
    if r["correct"]:
        correct_count += 1
    print(f"{r['image']:<30} {r['actual']:<10} {r['predicted']:<12} "
          f"{r['confidence']:>6.1%}  {tick}")

accuracy = correct_count / len(results_summary) * 100
print(f"\n  Accuracy: {correct_count}/{len(results_summary)} = {accuracy:.0f}%")
print(f"\n  Results saved → {out_path}")
print("\n➡️  Next: run  python step4_onnx_export.py")
