"""
STEP 2 — Train YOLOv8 Classifier on Metal Nut Dataset
Trains a model to classify: GOOD vs DEFECT
Time: ~10–20 min on CPU · ~3–5 min on GPU
"""

from ultralytics import YOLO
from pathlib import Path
import json, os

print("=" * 55)
print("  AnomalyLens+ — YOLOv8 Training")
print("=" * 55)

# Check dataset exists
if not Path("./dataset/train").exists():
    print("❌ Dataset not found! Run step1_prepare_dataset.py first.")
    exit()

# ── Load pretrained YOLOv8 nano classifier (lightest, fast on CPU) ────────────
# yolov8n-cls.pt = nano  (fastest, use this)
# yolov8s-cls.pt = small (better accuracy, slightly slower)
model = YOLO("yolov8n-cls.pt")

print("\n🚀 Starting training...")
print("   Model : YOLOv8-nano classifier")
print("   Epochs: 30")
print("   This will take ~10–15 minutes on CPU\n")

# ── Train ─────────────────────────────────────────────────────────────────────
results = model.train(
    data    = "./dataset",   # path to dataset folder
    epochs  = 30,            # 30 is enough for prototype (increase to 100 for final)
    imgsz   = 224,           # input image size (224 is standard for classification)
    batch   = 16,            # reduce to 8 if you get memory errors
    name    = "anomalylens_metalnut",
    project = "./runs",
    patience= 10,            # stop early if no improvement for 10 epochs
    verbose = True,
)

print("\n" + "=" * 55)
print("  ✅ Training Complete!")
print("=" * 55)

# ── Print results ─────────────────────────────────────────────────────────────
metrics = results.results_dict
print(f"\n  Top-1 Accuracy : {metrics.get('metrics/accuracy_top1', 0):.1%}")
print(f"  Top-5 Accuracy : {metrics.get('metrics/accuracy_top5', 0):.1%}")

# ── Save model path for other scripts ─────────────────────────────────────────
best_model = str(Path("./runs/classify/runs/anomalylens_metalnut/weights/best.pt").resolve())
with open("model_path.json", "w") as f:
    json.dump({"model_path": best_model}, f)

print(f"\n  Model saved at : {best_model}")
print("\n➡️  Next: run  python step3_test.py  to test your model")
print("➡️  Then: run  streamlit run app.py  for the full demo")
