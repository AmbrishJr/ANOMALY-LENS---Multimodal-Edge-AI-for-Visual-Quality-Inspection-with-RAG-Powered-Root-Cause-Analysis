# Deploying Anomaly Lens on NVIDIA DGX Spark

Step-by-step guide to run the app (Streamlit + YOLOv8 + Grad-CAM + ChromaDB) with a
local Ollama LLM on a DGX Spark (aarch64, Blackwell GPU).

> **Status:** these steps have not yet been tested on a Spark. The container build and
> GPU steps are the most likely places for a surprise — see [Troubleshooting](#troubleshooting).

## 0. Prerequisites (one-time)
```bash
nvidia-smi                                      # GPU visible?
docker --version && docker compose version
docker run --rm --gpus all ubuntu nvidia-smi    # Docker can see the GPU?
```
DGX OS normally ships with Docker and the NVIDIA container toolkit. If the last command
fails, fix that first.

## 1. Get the code
```bash
git clone https://github.com/renjmindy/ANOMALY-LENS---Multimodal-Edge-AI-for-Visual-Quality-Inspection-with-RAG-Powered-Root-Cause-Analysis.git anomalylens
cd anomalylens
```

## 2. Get the dataset
1. Download MVTec AD from https://www.mvtec.com/company/research/datasets/mvtec-ad
   (free registration; the data is licensed for non-commercial use).
2. Extract only the `metal_nut` category so you have `./metal_nut/train/good`,
   `./metal_nut/test/{good,bent,color,flip,scratch}`, etc.

## 3. Create the folders the containers mount
This stops Docker from creating them as root-owned.
```bash
mkdir -p runs dataset chroma_db demo_results
cp .env.example .env        # optional; defaults already work with compose
```

## 4. Check the Dockerfile base image
Open `Dockerfile` and make sure the tag in `BASE=nvcr.io/nvidia/pytorch:25.09-py3` exists.
Check current tags at https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch and
update it if needed. You may need `docker login nvcr.io` with an NGC API key.

## 4b. (Optional) Check that dependencies have aarch64 wheels
Before the long build, confirm every package in `requirements.txt` (and its dependencies)
ships a prebuilt aarch64 wheel. It only needs internet access and can run on any machine:
```bash
python scripts/check_aarch64_wheels.py                 # default: CPython 3.12
python scripts/check_aarch64_wheels.py --python 3.11   # if the base image uses another Python
```
It exits non-zero and lists any package with no usable wheel (these would be built from
source on the Spark). `torch`/`torchvision` are skipped because the NGC container provides
them. To match the container's Python, check `docker run --rm <base-image> python --version`.

## 5. Build and start
```bash
docker compose up -d --build
docker compose ps           # both 'ollama' and 'app' should be Up
```

## 6. Pull the LLM (first time only)
```bash
docker compose exec ollama ollama pull llama3.1:8b
```
With 128 GB of memory you can use a larger model, e.g. `ollama pull llama3.3:70b`. If you
do, set `LLM_MODEL=llama3.3:70b` in `.env` and run `docker compose up -d`.

### 5b / 6b. If Ollama is already running on the host
If `docker compose up` fails with `failed to bind host port 0.0.0.0:11434: address already in use`,
a host Ollama service owns that port (`sudo ss -ltnp | grep 11434`). Reuse it instead of the
container, so you don't download models twice:
```bash
ollama list                                   # pick an instruct model, e.g. qwen2.5:7b
echo "LLM_MODEL=qwen2.5:7b" >> .env
docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml up -d --no-deps app
```
Skip step 6 (nothing to pull). Prefer a non-"thinking" model: reasoning models such as
`qwen3` can use up the token limit on thoughts and break the report format. Use
`docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml ...` for every later
`docker compose` command in this guide, and open `http://<spark>:8501` as usual.
Alternative: keep the container and move its port with `OLLAMA_PORT=11435` in `.env`.

## 7. Confirm the GPU works inside the app container
```bash
docker compose exec app python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `True` and the GPU name.

## 8. Build the dataset split and train
```bash
docker compose exec app python step1_prepare_dataset.py
docker compose exec app python step2_train.py
```
Weights are written under `runs/` and `model_path.json` is updated with a relative path.

## 9. Evaluate
```bash
docker compose exec app python step3_test.py     # test-set metrics + false-alarm rate
docker compose exec app python step2b_kfold.py   # optional: 5-fold cross-validation
```
Results go to `demo_results/`. Compare with `PHASE1_RESULTS.md`; exact numbers will differ
slightly with a different GPU and library versions.

## 10. Benchmark and export
```bash
docker compose exec app python step4_onnx_export.py
cat demo_results/latency.json
```
Reports ONNX-CPU, PyTorch-CUDA and TensorRT-FP16 latency. Set `TRT=0` to skip TensorRT.

## 11. Build the RAG knowledge base
```bash
docker compose exec app python step5_build_knowledge_base.py
```
Should report 19 records.

## 12. Restart the app so it loads the new model and knowledge base
```bash
docker compose restart app
```
The app caches the model, so a restart is needed after training.

## 13. Open the UI
- From another machine: `http://<spark-hostname-or-ip>:8501`
- Or via SSH tunnel: `ssh -L 8501:localhost:8501 <user>@<spark>`, then `http://localhost:8501`

**Check the sidebar shows:**
- `🧠 Trained · best.pt` (if "Pretrained fallback", the weights weren't found)
- `📚 RAG · 19 cases`
- `🧠 LLM reasoning` (if "Retrieval-only", the app can't reach Ollama)

Then upload a metal-nut image and confirm you get a prediction, Grad-CAM heatmap,
retrieved cases and a report.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Build fails pulling the base image | Wrong tag or not logged in. Fix the tag (step 4) and `docker login nvcr.io`. |
| `torch.cuda.is_available()` is False | Check `docker run --gpus all ...` works. The compose `deploy.resources` GPU reservation needs a recent Docker Compose. |
| `pip install` replaces torch | Rebuild; `requirements.txt` deliberately omits torch. Check `pip list \| grep torch` for a CPU build pulled in by a dependency. |
| `address already in use` on port 11434 | A host Ollama owns the port. See step 5b/6b above, or set `OLLAMA_PORT=11435` in `.env`. |
| App shows "Retrieval-only" | `docker compose logs ollama`; check the model is pulled (`docker compose exec ollama ollama list`) and matches `LLM_MODEL`. |
| TensorRT skipped | The `tensorrt` package may be missing or incompatible with the base image; read the printed warning. |
| "Pretrained fallback" model | `model_path.json` path doesn't exist in the container. Check `ls runs/classify/*/weights/`. |
| Permission denied on `runs/` | Folder was created root-owned: `sudo chown -R $USER runs dataset chroma_db demo_results`. |
| Grad-CAM looks wrong or errors | Try `DEVICE=cpu` to rule out CUDA problems. |
