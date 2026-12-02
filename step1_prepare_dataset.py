"""
STEP 1 — Prepare Metal Nut Dataset for YOLOv8 (5-class classification)
Run this FIRST before anything else.

Converts the MVTec AD `metal_nut` folder structure into a YOLOv8 classification
dataset with a proper, reproducible, stratified 3-way split:

    dataset/
      train/  {good,bent,color,flip,scratch}/   70%
      val/    {good,bent,color,flip,scratch}/   15%   (early-stopping + tuning)
      test/   {good,bent,color,flip,scratch}/   15%   (held out — touch ONCE, at the end)
      good_holdout/good/                        the rest of the abundant "good"
                                                images, used later as a
                                                false-alarm-rate probe

Design decisions (documented so they can be defended in the viva):

* 5 classes instead of binary good/defect.  Telling *which* defect it is
  (bent / color / flip / scratch) is the interesting problem and is what the
  RAG root-cause step actually needs.
* MVTec `metal_nut` has ~220 good images but only ~22-25 of each defect.
  Training on all 220 good images makes the model lazy — it just learns to
  say "good".  We cap the good pool to `GOOD_CAP` so the 5 classes are
  roughly balanced, and spill the remaining good images into `good_holdout/`
  for a separate false-alarm measurement.
* The split is per-class (stratified) with a fixed RNG seed, so train/val/test
  never share an image and the split is identical on every machine.
"""

import json
import os
import random
import shutil
from pathlib import Path

# ─── Config ──────────────────────────────────────────────────────────────────
METAL_NUT_PATH = "./metal_nut"
OUTPUT_PATH    = "./dataset"
SEED           = 42
GOOD_CAP       = 60          # good images kept in the balanced split
SPLIT         = (0.70, 0.15, 0.15)   # train / val / test
DEFECT_TYPES  = ["bent", "color", "flip", "scratch"]
CLASSES       = ["good"] + DEFECT_TYPES
# ─────────────────────────────────────────────────────────────────────────────

src = Path(METAL_NUT_PATH)
dst = Path(OUTPUT_PATH)
rng = random.Random(SEED)

print("=" * 60)
print("  AnomalyLens+ — Dataset Preparation (5-class, stratified)")
print("=" * 60)

if not src.exists():
    raise SystemExit(f"❌ {src} not found. Put the MVTec metal_nut folder there.")

# ── Fresh output tree ────────────────────────────────────────────────────────
if dst.exists():
    # Clear the contents but keep the folder itself: in Docker, ./dataset is a bind
    # mount and rmtree on the mount point fails with "Device or resource busy".
    for child in dst.iterdir():
        shutil.rmtree(child) if child.is_dir() else child.unlink()
for split in ["train", "val", "test"]:
    for cls in CLASSES:
        (dst / split / cls).mkdir(parents=True, exist_ok=True)
(dst / "good_holdout" / "good").mkdir(parents=True, exist_ok=True)


def gather(class_name):
    """
    All source PNGs for a class as (path, unique_stem) pairs, sorted for
    determinism.  The unique stem keeps images traceable and avoids name
    collisions (metal_nut/train/good and metal_nut/test/good both contain
    000.png, 013.png, ...).
    """
    pairs = []
    if class_name == "good":
        for p in sorted((src / "train" / "good").glob("*.png")):
            pairs.append((p, f"good_train_{p.stem}"))
        for p in sorted((src / "test" / "good").glob("*.png")):
            pairs.append((p, f"good_test_{p.stem}"))
    else:
        for p in sorted((src / "test" / class_name).glob("*.png")):
            pairs.append((p, f"{class_name}_{p.stem}"))
    return pairs


def copy_writable(src_path, dst_path):
    """Copy contents only, then make the copy writable (MVTec files are 0444,
    so shutil.copy2 would produce read-only files that break re-runs)."""
    shutil.copyfile(src_path, dst_path)
    os.chmod(dst_path, 0o644)


def split_indices(n):
    """Return (train_idx, val_idx, test_idx) counts for n items."""
    n_train = round(n * SPLIT[0])
    n_val   = round(n * SPLIT[1])
    # guarantee at least 1 val and 1 test when we have the images to spare
    n_val   = max(1, n_val) if n >= 3 else n_val
    n_test  = n - n_train - n_val
    if n_test < 1 and n >= 3:
        n_test = 1
        n_train = n - n_val - n_test
    return n_train, n_val, n_test


manifest = {"seed": SEED, "good_cap": GOOD_CAP, "split": SPLIT, "classes": {}}
counts = {s: {c: 0 for c in CLASSES} for s in ["train", "val", "test"]}
holdout_count = 0

for cls in CLASSES:
    imgs = gather(cls)
    rng.shuffle(imgs)

    if cls == "good" and len(imgs) > GOOD_CAP:
        holdout = imgs[GOOD_CAP:]
        imgs    = imgs[:GOOD_CAP]
        for path, stem in holdout:
            copy_writable(path, dst / "good_holdout" / "good" / f"{stem}.png")
        holdout_count = len(holdout)

    n_train, n_val, n_test = split_indices(len(imgs))
    buckets = {
        "train": imgs[:n_train],
        "val":   imgs[n_train:n_train + n_val],
        "test":  imgs[n_train + n_val:],
    }

    manifest["classes"][cls] = {}
    for split, files in buckets.items():
        for path, stem in files:
            copy_writable(path, dst / split / cls / f"{stem}.png")
        counts[split][cls] = len(files)
        manifest["classes"][cls][split] = [stem for _, stem in files]

# ── Manifest + summary ──────────────────────────────────────────────────────
with open(dst / "split_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

hdr = f"{'class':<10}" + "".join(f"{s:>8}" for s in ["train", "val", "test"]) + f"{'total':>8}"
print("\n" + hdr)
print("-" * len(hdr))
for cls in CLASSES:
    row = f"{cls:<10}"
    tot = 0
    for s in ["train", "val", "test"]:
        row += f"{counts[s][cls]:>8}"
        tot += counts[s][cls]
    print(row + f"{tot:>8}")
print("-" * len(hdr))
totals = [sum(counts[s].values()) for s in ["train", "val", "test"]]
print(f"{'TOTAL':<10}" + "".join(f"{t:>8}" for t in totals) + f"{sum(totals):>8}")
print(f"\n  good_holdout (false-alarm probe): {holdout_count} images")
print(f"  Split manifest written to: {dst / 'split_manifest.json'}")
print("\n➡️  Next: python step2_train.py")
