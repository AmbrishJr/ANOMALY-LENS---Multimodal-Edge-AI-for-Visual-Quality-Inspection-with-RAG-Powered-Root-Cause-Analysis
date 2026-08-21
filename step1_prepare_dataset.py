"""
STEP 1 — Prepare Metal Nut Dataset for YOLOv8
Run this FIRST before anything else.
It converts MVTec folder structure → YOLOv8 classification format
"""

import os
import shutil
from pathlib import Path

# ─── CHANGE THIS to where your metal_nut folder is ───────────────────────────
METAL_NUT_PATH = "./metal_nut"   # e.g. "C:/Users/Ambrish/metal_nut" on Windows
OUTPUT_PATH    = "./dataset"     # where the new dataset will be created
# ─────────────────────────────────────────────────────────────────────────────

src = Path(METAL_NUT_PATH)
dst = Path(OUTPUT_PATH)

defect_types = ["bent", "color", "flip", "scratch"]

print("=" * 55)
print("  AnomalyLens+ — Dataset Preparation")
print("=" * 55)

# Create output folders
for split in ["train", "val"]:
    for cls in ["good", "defect"]:
        (dst / split / cls).mkdir(parents=True, exist_ok=True)

count = {"train_good": 0, "train_defect": 0,
         "val_good": 0,   "val_defect": 0}

# ── TRAIN — good images (use 80% train, 20% val) ─────────────────────────────
good_train_imgs = list((src / "train" / "good").glob("*.png"))
split_idx = int(len(good_train_imgs) * 0.8)

for i, img in enumerate(good_train_imgs):
    target = dst / ("train" if i < split_idx else "val") / "good" / img.name
    shutil.copy2(img, target)
    if i < split_idx:
        count["train_good"] += 1
    else:
        count["val_good"] += 1

# ── TEST — defect images → train/defect + val/defect ─────────────────────────
for defect in defect_types:
    defect_imgs = list((src / "test" / defect).glob("*.png"))
    split_idx_d = max(1, int(len(defect_imgs) * 0.8))

    for i, img in enumerate(defect_imgs):
        # rename to include defect type so we know which defect it is
        new_name = f"{defect}_{img.name}"
        target = dst / ("train" if i < split_idx_d else "val") / "defect" / new_name
        shutil.copy2(img, target)
        if i < split_idx_d:
            count["train_defect"] += 1
        else:
            count["val_defect"] += 1

# ── TEST — good test images → val/good ───────────────────────────────────────
for img in (src / "test" / "good").glob("*.png"):
    shutil.copy2(img, dst / "val" / "good" / f"test_{img.name}")
    count["val_good"] += 1

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n✅ Dataset prepared at: {dst.resolve()}")
print(f"\n   Train → good:   {count['train_good']} images")
print(f"   Train → defect: {count['train_defect']} images")
print(f"   Val   → good:   {count['val_good']} images")
print(f"   Val   → defect: {count['val_defect']} images")
total = sum(count.values())
print(f"\n   Total: {total} images across 2 classes")
print("\n➡️  Next: run  python step2_train.py")
