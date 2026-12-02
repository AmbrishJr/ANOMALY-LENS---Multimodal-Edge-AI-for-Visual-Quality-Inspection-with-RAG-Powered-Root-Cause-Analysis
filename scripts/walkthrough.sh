#!/usr/bin/env bash
# Guided run of pipeline steps 1-5 inside the app container, for screen recordings.
#
#   scripts/walkthrough.sh              # pause for Enter between steps (default)
#   PAUSE=5 scripts/walkthrough.sh      # auto-continue after 5 s instead
#   PAUSE=0 scripts/walkthrough.sh      # no pauses
#   SKIP="1 4" scripts/walkthrough.sh   # skip steps (space-separated numbers)
#
# Run it from the repo root on the machine that hosts the containers.
# It uses docker-compose.host-ollama.yml automatically when that file exists
# (override with COMPOSE_FILES="-f a.yml -f b.yml").
#
# NOTE: steps 1 and 2 overwrite ./dataset and the trained weights under ./runs.
set -uo pipefail

PAUSE="${PAUSE:-enter}"
SKIP="${SKIP:-}"

if [ -z "${COMPOSE_FILES:-}" ]; then
  COMPOSE_FILES="-f docker-compose.yml"
  [ -f docker-compose.host-ollama.yml ] && COMPOSE_FILES="$COMPOSE_FILES -f docker-compose.host-ollama.yml"
fi
DC="docker compose $COMPOSE_FILES"
TTY_FLAG=""; [ -t 0 ] || TTY_FLAG="-T"

if [ -t 1 ]; then B=$'\033[1m'; C=$'\033[36m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; N=$'\033[0m'
else B=""; C=""; G=""; Y=""; R=""; N=""; fi

banner() {   # banner "title" "what to point at"
  echo
  echo "${C}============================================================${N}"
  echo "${B}${C}  $1${N}"
  echo "${C}============================================================${N}"
  [ -n "${2:-}" ] && echo "${Y}  Look for:${N} $2"
  echo
}

wait_next() {
  case "$PAUSE" in
    0) ;;
    enter) read -r -p "${B}Press Enter to continue...${N} " _ ;;
    *) echo "${Y}(continuing in ${PAUSE}s)${N}"; sleep "$PAUSE" ;;
  esac
}

skipped() { case " $SKIP " in *" $1 "*) return 0;; esac; return 1; }

run_step() {   # run_step <n> <title> <look-for> <command...>
  local n="$1" title="$2" look="$3"; shift 3
  if skipped "$n"; then echo "${Y}Skipping step $n${N}"; return 0; fi
  banner "Step $n: $title" "$look"
  echo "${B}\$ $*${N}"
  local t0=$SECONDS
  "$@"
  local rc=$?
  local dt=$((SECONDS - t0))
  if [ $rc -ne 0 ]; then
    echo; echo "${R}Step $n failed (exit $rc) after ${dt}s.${N}"; exit $rc
  fi
  echo; echo "${G}Step $n done in ${dt}s.${N}"
  STEP_TIMES+=("step $n: ${dt}s")
  wait_next
}

STEP_TIMES=()
TOTAL0=$SECONDS

# ── preflight ───────────────────────────────────────────────────────────────
banner "Anomaly Lens pipeline walkthrough" "five steps: data, train, test, export + benchmark, knowledge base"
if ! $DC ps --status running --services 2>/dev/null | grep -qx app; then
  echo "${R}The 'app' container is not running. Start it first:${N}"
  echo "  $DC up -d --no-deps app"; exit 1
fi
if [ ! -d metal_nut/test ]; then
  echo "${R}./metal_nut/test not found. Extract the MVTec metal_nut folder here first (see DEPLOY.md).${N}"; exit 1
fi
echo "GPU:   $($DC exec $TTY_FLAG app python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only)')" 2>/dev/null | tail -1)"
echo "Data:  $(ls metal_nut/test | tr '\n' ' ')"
wait_next

# ── the five steps ──────────────────────────────────────────────────────────
run_step 1 "Prepare the dataset" \
  "train/val/test counts per class, and the 182-image good_holdout (false-alarm probe)" \
  $DC exec $TTY_FLAG app python step1_prepare_dataset.py

run_step 2 "Train the 5-class classifier" \
  "the GPU name, image size 256, early stopping, final val accuracy and best weights path" \
  $DC exec $TTY_FLAG app python step2_train.py

run_step 3 "Evaluate on the held-out test set" \
  "per-class precision/recall, overall accuracy, any-defect recall, false-alarm rate" \
  $DC exec $TTY_FLAG app python step3_test.py

run_step 4 "Export to ONNX / TensorRT and benchmark" \
  "latency for ONNX-CPU, PyTorch-CUDA and TensorRT-FP16" \
  $DC exec $TTY_FLAG app python step4_onnx_export.py

run_step 5 "Build the RAG knowledge base" \
  "19 records by defect type and the smoke-query result" \
  $DC exec $TTY_FLAG app python step5_build_knowledge_base.py

# ── summary ─────────────────────────────────────────────────────────────────
banner "Summary" ""
printf '  %s\n' "${STEP_TIMES[@]}"
echo "  total: $((SECONDS - TOTAL0))s"
echo
python3 - <<'EOF' 2>/dev/null || true
import json, pathlib
t = pathlib.Path("demo_results/test_metrics.json")
l = pathlib.Path("demo_results/latency.json")
if t.exists():
    m = json.loads(t.read_text())
    print("  test metrics file: demo_results/test_metrics.json")
    for k in ("accuracy", "macro_f1", "defect_recall_any", "false_alarm_rate"):
        if k in m:
            print(f"    {k}: {m[k]}")
if l.exists():
    r = json.loads(l.read_text())["results"]
    print("  latency (ms, FPS):")
    for k, v in r.items():
        print(f"    {k:<14} {v['mean_ms']} ms  {v['fps']} FPS")
EOF
echo
echo "${B}Next:${N} $DC restart app   # then open http://localhost:8501"
