#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

NGPUS="${NGPUS:-8}"
GPU_OFFSET="${GPU_OFFSET:-0}"
LIMIT="${LIMIT:-0}"
SOURCE="${1:-all}"

run_hq() {
    echo "[run] HQ-OpenHumanVid (${NGPUS} workers)"
    python -m memory.run_memory --source hq --ngpus "${NGPUS}" --gpu_offset "${GPU_OFFSET}" --limit "${LIMIT}"
}

run_easycom() {
    echo "[run] EasyCom (${NGPUS} workers)"
    python -m memory.run_memory --source easycom --ngpus "${NGPUS}" --gpu_offset "${GPU_OFFSET}" --limit "${LIMIT}"
}

run_eval() {
    echo "[eval] EasyCom binding accuracy"
    python -m memory.eval_binding --source easycom --out outputs/easycom/eval_results.json
}

case "${SOURCE}" in
    hq)      run_hq ;;
    easycom) run_easycom ;;
    eval)    run_eval ;;
    all)     run_hq; run_easycom; run_eval ;;
    *)       echo "Usage: bash run_memory.sh {hq|easycom|eval|all}"; exit 1 ;;
esac
echo "[done]"
