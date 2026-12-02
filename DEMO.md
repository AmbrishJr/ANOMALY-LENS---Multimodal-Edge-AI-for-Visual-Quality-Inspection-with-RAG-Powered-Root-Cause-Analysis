# Demo plan (~10 minutes)

A run-of-show for demoing Anomaly Lens on the DGX Spark. Do the dry run (section 2) once
before the real demo.

## 1. Before the demo (10 min ahead)
```bash
cd ~/aipost/anomalylens
alias dc='docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml'
dc ps                                            # app should be Up
dc restart app                                   # fresh session stats
curl -s localhost:11434/api/tags | head -c 100   # Ollama answers
ollama ps                                        # what is loaded in GPU memory
```
- **Warm up the LLM:** `ollama run qwen2.5:7b "hi"` once, so the first report isn't slow.
- **Free GPU memory if needed:** `ollama stop qwen3-vl:30b` and `ollama stop qwen3:30b-a3b`.
- **Connect:** SSH tunnel `ssh -L 8501:localhost:8501 jtron-prd@192.168.3.53`, then open
  `http://localhost:8501`. A colleague on the LAN can open `http://192.168.3.53:8501` if
  the ufw rule for 192.168.3.0/24 is in place.

## 2. Dry run (5 min, once)
Click all five demo buttons (**Bent, Color, Flip, Scratch, Good**) and note which look
right. `Color` was the weakest class in testing, so avoid it live unless it works for you.
Copy a few images from `dataset/test/` to your laptop for the upload step.

## 3. Script

| Step | Do | Say |
|---|---|---|
| 1. The problem (1 min) | Open the app, point at the title. | "Spots a defect on a metal nut, says *which* defect, and explains the likely cause. All of it runs on this one box, no cloud." |
| 2. System status (30 s) | Point at the sidebar chips. | "Trained model, 19-case knowledge base, local LLM — all on the DGX Spark." |
| 3. A good part (1 min) | Click **Good**. | "A good part passes. On 182 unseen good images, 2.7% were falsely flagged." |
| 4. A defect (3 min) | Click **Flip** or **Scratch** (perfect classes in testing). | Walk through: prediction + confidence → **Grad-CAM heatmap** ("where the model looked") → **retrieved similar cases** → the **report** and its source chip. |
| 5. The RAG (1 min) | Point at retrieved cases, then the chip. | "The report isn't free-form LLM text; it is grounded in these retrieved cases." |
| 6. Review (1 min) | Move the **Confidence threshold** slider; show Inspector Queue and Session Stats. | "Low-confidence results can be routed to a human reviewer." |
| 7. Upload (1 min) | Upload an image from `dataset/test/`. | "Works on any new image, not only the demos." |

## 4. The honest numbers
- **Cross-validation (quote this):** 95.4% ± 3.2% accuracy, 5-fold.
- **Held-out test:** 87.5% accuracy on 24 images; any-defect recall 93.3% (14/15 caught).
- **False alarms:** 2.7% (5/182 unseen good images).
- **Speed (batch 1, 256 px, GB10):** TensorRT FP16 0.85 ms (~1170 FPS); PyTorch-CUDA 1.04 ms;
  ONNX on CPU only 5.2 ms (191 FPS).
- **Limits:** `color` is the hardest class and `bent` is subtle; only ~16 training images
  per defect class; one MVTec category (`metal_nut`); the 19 knowledge-base cases are
  hand-written seed data, not real plant history.

## 5. If something goes wrong

| Problem | Quick fix |
|---|---|
| Page won't load | `dc restart app`, wait ~10 s, reload; check the SSH tunnel is still open. |
| Chip says `Retrieval-only` | LLM slow or down; the report still comes from the retrieved cases. Say so and carry on. |
| Slow first report | The model is loading; wait. |
| A wrong prediction | Use it: "that is why we have a confidence threshold and a human review queue." |

## 6. After the demo
Close the tunnel. If you opened the LAN firewall only for the demo, remove it:
`sudo ufw delete allow from 192.168.3.0/24`.
