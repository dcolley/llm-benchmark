#!/usr/bin/env bash
# Qwen4-35B-A3B (NVFP4, RadixArk) + DFlash2 drafter on one DGX Spark (GB10) with SGLang. Port 8000, OpenAI API.
set -euo pipefail
IMAGE="${IMAGE:-lmsysorg/sglang:qwen4}"
NAME="${NAME:-qwen4-35b-a3b-sglang-dflash2}"
MODEL="${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
CTX="${CTX:-262144}"
MEMFRAC="${MEMFRAC:-0.65}"          # cookbook value for NVFP4 on Spark (27-31 GiB RAM headroom)
PARALLEL="${PARALLEL:-8}"
PORT="${PORT:-8000}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
docker run -d --name "$NAME" --restart no --gpus all --ipc host --net host \
  -v "$HF_CACHE":/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  "$IMAGE" \
  python3 -m sglang.launch_server \
    --model-path "$MODEL" --served-model-name qwen4-35b-a3b --trust-remote-code --tp 1 \
    --context-length "$CTX" --mem-fraction-static "$MEMFRAC" --max-running-requests "$PARALLEL" \
    --no-ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 \
    --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification \
    --reasoning-parser qwen4 --tool-call-parser qwen4 \
    --host 0.0.0.0 --port "$PORT" ${EXTRA_ARGS:-}
