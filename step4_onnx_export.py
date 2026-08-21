"""
STEP 4 — Export to ONNX (Edge AI Deployment)
Converts your trained model to ONNX format.
This is the Edge AI part of your project!
"""

import json
import os
import time
from pathlib import Path
from ultralytics import YOLO

print("=" * 55)
print("  AnomalyLens+ — ONNX Edge Export")
print("=" * 55)

# Load model
try:
    with open("model_path.json") as f:
        model_path = json.load(f)["model_path"]
except:
    runs = list(Path("./runs").glob("**/best.pt"))
    model_path = str(runs[-1]) if runs else None

if not model_path:
    print("❌ No trained model found! Run step2_train.py first.")
    exit()

model = YOLO(model_path)

print(f"\n📦 Exporting to ONNX...")
print("   Format: ONNX (Open Neural Network Exchange)")
print("   This enables deployment on any edge device")
print("   without requiring PyTorch or cloud connectivity\n")

# Export
onnx_path = model.export(format="onnx", imgsz=224, simplify=True)
onnx_size = os.path.getsize(str(onnx_path)) / (1024*1024)
pt_size   = os.path.getsize(model_path) / (1024*1024)

print("\n" + "=" * 55)
print("  ✅ ONNX Export Complete!")
print("=" * 55)
print(f"\n  PyTorch model  : {pt_size:.1f} MB")
print(f"  ONNX model     : {onnx_size:.1f} MB")
print(f"  Saved at       : {onnx_path}")

# Save onnx path
with open("model_path.json", "r") as f:
    data = json.load(f)
data["onnx_path"] = str(onnx_path)
with open("model_path.json", "w") as f:
    json.dump(data, f)

# Benchmark inference speed
print("\n⚡ Benchmarking inference speed...")
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession(str(onnx_path), 
       providers=['CPUExecutionProvider'])
dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
input_name = sess.get_inputs()[0].name

# Warmup
for _ in range(3):
    sess.run(None, {input_name: dummy})

# Benchmark
times = []
for _ in range(20):
    start = time.perf_counter()
    sess.run(None, {input_name: dummy})
    times.append((time.perf_counter() - start) * 1000)

avg_ms = sum(times) / len(times)
fps    = 1000 / avg_ms

print(f"\n  Avg latency : {avg_ms:.1f} ms")
print(f"  Throughput  : {fps:.0f} FPS")
print(f"\n  {'✅ Real-time capable!' if fps > 30 else '⚠️ May need optimization for real-time'}")
print("\n➡️  All backend steps done!")
print("➡️  Final step: run  streamlit run app.py")
