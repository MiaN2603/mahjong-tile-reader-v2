#!/usr/bin/env bash
set -euo pipefail

# Parameterized Plan B 3-Stage Training & Full Dual-View Evaluation Template
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-./outputs}"
BATCH_SIZE="${BATCH_SIZE:-192}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
AMP_MODE="${AMP_MODE:-bf16}"
COMPILE_FLAG="${COMPILE_FLAG:---compile}"

OUT_MAIN="${OUT_DIR}/ckpts_stage1"
OUT_ANNEAL="${OUT_DIR}/ckpts_anneal"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "$OUT_MAIN" "$OUT_ANNEAL" "$LOG_DIR"

echo "=== [Stage 1/3] Plan B Main Training (2 Full Epochs, B=${BATCH_SIZE}, K=8 mid_late, Bucket=4096) ==="
STAGE1_RESUME_ARG=()
if [ -f "${OUT_MAIN}/latest.pth" ]; then
  STAGE1_RESUME_ARG=(--resume "${OUT_MAIN}/latest.pth")
fi
python -u "${REPO_ROOT}/scripts/train.py" \
  --train-dir "${DATA_DIR}/train_full" \
  --val-dir "${DATA_DIR}/val_full" \
  --out-dir "${OUT_MAIN}" \
  --epochs 2 \
  --batch-size "${BATCH_SIZE}" \
  --val-batch-size "${VAL_BATCH_SIZE}" \
  --max-sup-steps 8 \
  --sup-sample-mode mid_late \
  --bucket-window 4096 \
  --val-sup-steps 0 \
  --max-val-hands-epoch 25000 \
  --lr 7.5e-4 \
  --amp "${AMP_MODE}" \
  --num-workers "${NUM_WORKERS}" \
  --log-every 200 \
  --save-every-steps 2000 \
  ${COMPILE_FLAG} \
  "${STAGE1_RESUME_ARG[@]}" \
  2>&1 | tee -a "${LOG_DIR}/train_stage1.log"

echo "=== [Stage 2/3] 2023-2026 Modern Annealing (0.6 Epoch, K=16 uniform for unbiased ECE) ==="
STAGE2_CKPT_ARG=(--init-ckpt "${OUT_MAIN}/best.pth")
if [ -f "${OUT_ANNEAL}/latest.pth" ]; then
  STAGE2_CKPT_ARG=(--resume "${OUT_ANNEAL}/latest.pth")
fi
python -u "${REPO_ROOT}/scripts/train.py" \
  --train-dir "${DATA_DIR}/train_full" \
  --val-dir "${DATA_DIR}/val_full" \
  --out-dir "${OUT_ANNEAL}" \
  "${STAGE2_CKPT_ARG[@]}" \
  --min-year 2023 \
  --epochs 1 \
  --max-steps 22243 \
  --batch-size "${BATCH_SIZE}" \
  --val-batch-size "${VAL_BATCH_SIZE}" \
  --max-sup-steps 16 \
  --sup-sample-mode uniform \
  --bucket-window 4096 \
  --val-sup-steps 0 \
  --max-val-hands-epoch 25000 \
  --lr 1.2e-4 \
  --min-lr-ratio 0.05 \
  --amp "${AMP_MODE}" \
  --num-workers "${NUM_WORKERS}" \
  --log-every 200 \
  --save-every-steps 2000 \
  ${COMPILE_FLAG} \
  --seed 2029 \
  2>&1 | tee -a "${LOG_DIR}/train_stage2_anneal.log"

echo "=== [Stage 3/3] Full Dual-View Evaluation (Egocentric & Public-Only) ==="
python -u "${REPO_ROOT}/scripts/train.py" \
  --train-dir "${DATA_DIR}/train_full" \
  --val-dir "${DATA_DIR}/val_full" \
  --out-dir "${OUT_ANNEAL}" \
  --init-ckpt "${OUT_ANNEAL}/best.pth" \
  --val-batch-size "${VAL_BATCH_SIZE}" \
  --val-sup-steps 0 \
  --amp "${AMP_MODE}" \
  --num-workers "${NUM_WORKERS}" \
  --eval-only \
  > "${LOG_DIR}/eval_final_ego.json"

python -u "${REPO_ROOT}/scripts/train.py" \
  --train-dir "${DATA_DIR}/train_full" \
  --val-dir "${DATA_DIR}/val_full" \
  --out-dir "${OUT_ANNEAL}" \
  --init-ckpt "${OUT_ANNEAL}/best.pth" \
  --val-batch-size "${VAL_BATCH_SIZE}" \
  --val-sup-steps 0 \
  --amp "${AMP_MODE}" \
  --num-workers "${NUM_WORKERS}" \
  --eval-only \
  --eval-public-only \
  > "${LOG_DIR}/eval_final_public.json"

echo "PLAN_B_COMPLETE"
