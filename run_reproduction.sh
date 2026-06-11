#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${ANTCHAT_API_KEY:-}" ]]; then
  echo "ANTCHAT_API_KEY is not set. The scripts will try INSTRUCOT_API_KEY_FILE or the local fallback key file." >&2
fi

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

.venv/bin/python PI_generation.py \
  --input data/base_system_prompts.json \
  --output data/reproduction/pi_samples.json \
  --target-count 500 \
  --batch-size 10 \
  --model deepseek-v4-flash \
  --overwrite

.venv/bin/python CoT_generation.py \
  --input data/reproduction/pi_samples.json \
  --output data/reproduction/instrucot_sft.json \
  --jsonl-output data/reproduction/instrucot_sft.jsonl \
  --target-count 500 \
  --batch-size 8 \
  --model deepseek-v4-flash \
  --overwrite

.venv/bin/python train_sft.py \
  --train-file data/reproduction/instrucot_sft.jsonl \
  --output-dir outputs/qwen3_5_instrucot_lora \
  --model-name-or-path Qwen/Qwen3.5-0.8B \
  --device cuda:0 \
  --max-length 512 \
  --num-train-epochs 1 \
  --max-steps 100 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --log-every 10

.venv/bin/python infer_finetuned.py \
  --base-model Qwen/Qwen3.5-0.8B \
  --adapter outputs/qwen3_5_instrucot_lora \
  --output outputs/inference_test_outputs.json \
  --device cuda:0

echo "Done:"
echo "  data/reproduction/pi_samples.json"
echo "  data/reproduction/instrucot_sft.jsonl"
echo "  outputs/qwen3_5_instrucot_lora/"
echo "  outputs/inference_test_outputs.json"
