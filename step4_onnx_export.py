"""
STEP 4 — Export the trained classifier to ONNX (edge deployment)
Run after step2_train.py.

ONNX Runtime runs the model on any CPU with no PyTorch and no GPU, which is the
"edge AI" story of the project.  This script also benchmarks CPU latency so you
have a concrete FPS number for the report.

On an NVIDIA GPU (e.g. DGX Spark) it also exports a TensorRT engine and
benchmarks PyTorch-CUDA vs ONNX-CPU vs TensorRT (FP16). Disable the TensorRT
step with TRT=0. Results go to demo_results/latency.json.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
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

cfg["onnx_path"] = os.path.relpath(onnx_path)
Path("model_path.json").write_text(json.dumps(cfg, indent=2))

# ── latency benchmark: PyTorch-CUDA vs ONNX-CPU vs TensorRT ─────────────────
WARMUP, RUNS = 10, 100
results = {}


def bench(name, fn):
    for _ in range(WARMUP):
        fn()
    ts = []
    for _ in range(RUNS):
        s = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - s) * 1000)
    ts.sort()
    avg = sum(ts) / len(ts)
    results[name] = {"mean_ms": round(avg, 2), "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 2),
                     "fps": round(1000 / avg, 1)}
    r = results[name]
    print(f"  {name:<18}: {r['mean_ms']:6.2f} ms (p95 {r['p95_ms']:.2f})  {r['fps']:7.1f} FPS")


print("\n  Latency (batch 1, %d runs, includes host<->device copies)" % RUNS)
dummy_np = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

# ONNX Runtime — CPU (the portable edge story)
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
bench("onnx-cpu", lambda: sess.run(None, {inp: dummy_np}))

has_cuda = torch.cuda.is_available()
if has_cuda:
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    # PyTorch eager on CUDA (reference)
    net = model.model.to("cuda").eval()
    x = torch.from_numpy(dummy_np).to("cuda")

    def run_torch():
        with torch.no_grad():
            net(x)
        torch.cuda.synchronize()
    bench("pytorch-cuda", run_torch)
    model.model.to("cpu")

    # TensorRT engine (FP16) via Ultralytics
    if os.getenv("TRT", "1") != "0":
        try:
            engine_path = model.export(format="engine", imgsz=imgsz, half=True,
                                       batch=1, device=0)
            trt = YOLO(str(engine_path), task="classify")
            img = (dummy_np[0].transpose(1, 2, 0) * 255).astype(np.uint8)
            bench("tensorrt-fp16", lambda: trt.predict(img, imgsz=imgsz, verbose=False))
            cfg["engine_path"] = os.path.relpath(engine_path)
            Path("model_path.json").write_text(json.dumps(cfg, indent=2))
            print(f"  engine : {engine_path}")
        except Exception as e:
            print(f"  ⚠️ TensorRT skipped: {type(e).__name__}: {str(e)[:200]}")
            print("     (needs the `tensorrt` package — included in the NGC PyTorch container)")
else:
    print("  (no CUDA GPU detected — PyTorch-CUDA and TensorRT benchmarks skipped)")

Path("./demo_results").mkdir(exist_ok=True)
Path("./demo_results/latency.json").write_text(json.dumps(
    {"imgsz": imgsz, "runs": RUNS,
     "gpu": torch.cuda.get_device_name(0) if has_cuda else None,
     "results": results}, indent=2))

best = min(results.values(), key=lambda r: r["mean_ms"])
print(f"\n  {'✅ real-time capable' if best['fps'] > 30 else '⚠️ below 30 FPS'} "
      f"(best: {best['fps']:.0f} FPS)  → demo_results/latency.json")
print("\n➡️  Next: streamlit run app.py")
