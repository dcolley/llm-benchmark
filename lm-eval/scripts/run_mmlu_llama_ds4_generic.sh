#!/usr/bin/env bash
# Run the standard mmlu_llama_ds4 suite (same task, prompt and sampling as
# run_mmlu_llama_qwen38_27b_fp8.sh) against any OpenAI-compatible chat server.
# Used for Qwen4-35B-A3B and Inkling 2 Mini so results stay comparable.
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL_ID="${MODEL_ID:?set MODEL_ID}"
OUT_DIR="${OUT_DIR:?set OUT_DIR}"
VENV="${VENV:-$ROOT/.venv}"                 # venv that has lm-eval==0.4.12
INCLUDE_PATH="${INCLUDE_PATH:-$ROOT/custom_tasks/mmlu_llama_ds4}"
NUM_CONCURRENT="${NUM_CONCURRENT:-8}"       # standard suite uses 8
MAX_TOKENS="${MAX_TOKENS:-64}"              # standard suite uses 64
DEFAULT_CTK='{"enable_thinking":false}'      # standard: thinking off
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS:-$DEFAULT_CTK}"
LIMIT="${LIMIT:-}"
EXTRA_ARGS=()

FOREGROUND=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit) LIMIT="$2"; shift 2 ;;
    --foreground|-f) FOREGROUND=1; shift ;;
    -h|--help) echo "Env: MODEL_ID OUT_DIR [BASE_URL VENV NUM_CONCURRENT MAX_TOKENS CHAT_TEMPLATE_KWARGS]"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/run.log"
CACHE="$OUT_DIR/cache.db"

# shellcheck disable=SC1091
source "$VENV/bin/activate"
cd "$ROOT"
[[ -n "$LIMIT" ]] && EXTRA_ARGS+=(--limit "$LIMIT")

CMD=(
  lm-eval --model local-chat-completions
  --model_args "base_url=${BASE_URL}/v1/chat/completions,model=${MODEL_ID},num_concurrent=${NUM_CONCURRENT},tokenizer_backend=none,timeout=600,max_retries=5"
  --include_path "$INCLUDE_PATH"
  --tasks mmlu_llama_ds4
  --apply_chat_template
  --fewshot_as_multiturn
  --system_instruction "You are a helpful assistant. /no_think. Give no explanation. Reply only: The best answer is X."
  --gen_kwargs "{\"max_tokens\":${MAX_TOKENS},\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"min_p\":0.0,\"until\":[],\"chat_template_kwargs\":${CHAT_TEMPLATE_KWARGS}}"
  --use_cache "$CACHE"
  --log_samples
  --output_path "$OUT_DIR"
  "${EXTRA_ARGS[@]}"
)
echo "Running: ${CMD[*]}"
if [[ "$FOREGROUND" -eq 1 ]]; then
  "${CMD[@]}" 2>&1 | tee -a "$LOG"
else
  nohup "${CMD[@]}" >>"$LOG" 2>&1 &
  echo "lm-eval pid=$!"
fi
