"""
STEP 4 — Export the trained classifier to ONNX (edge deployment)
Run after step2_train.py.

ONNX Runtime runs the model on any CPU with no PyTorch and no GPU, which is the
"edge AI" story of the project.  This script also benchmarks CPU latency so you
have a concrete FPS number for the report.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

cfg = json.loads(Path("model_path.json").read_text())
model_path = cfg["model_path"]
imgsz = int(cfg.get("imgsz", 224))

print("=" * 60)
print("  AnomalyLens+ — ONNX Edge Export")
print("=" * 60)
print(f"  source : {model_path}")
print(f"  imgsz  : {imgsz}\n")

model = YOLO(model_path)
onnx_path = model.export(format="onnx", imgsz=imgsz, simplify=True, opset=12)

onnx_mb = os.path.getsize(str(onnx_path)) / 1e6
pt_mb   = os.path.getsize(model_path) / 1e6
print(f"\n  PyTorch : {pt_mb:.1f} MB")
print(f"  ONNX    : {onnx_mb:.1f} MB")
print(f"  saved   : {onnx_path}")

cfg["onnx_path"] = str(Path(onnx_path).resolve())
Path("model_path.json").write_text(json.dumps(cfg, indent=2))

# ── CPU latency benchmark ──────────────────────────────────────────────────
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
dummy = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
for _ in range(5):
    sess.run(None, {inp: dummy})
t = []
for _ in range(30):
    s = time.perf_counter()
    sess.run(None, {inp: dummy})
    t.append((time.perf_counter() - s) * 1000)
avg = sum(t) / len(t)
print(f"\n  CPU latency : {avg:.1f} ms  ({1000/avg:.0f} FPS)")
print(f"  {'✅ real-time capable' if 1000/avg > 30 else '⚠️ below 30 FPS'}")
print("\n➡️  Next: streamlit run app.py")
