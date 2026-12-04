# Inkling 2 Mini on DGX Spark (TensorFold) - benchmark notes

Inkling 2 Mini served by [TensorFold](https://github.com/ashhart/TensorFold) 1.3.2 (native CUDA engine) on one DGX Spark (GB10), OpenAI-compatible API,
model id `inkling-2-mini`. This folder documents **how it was benchmarked**, not how to install it: the server was already running and was
only called through its HTTP endpoint (no restart, recreate or config change). Follow the TensorFold docs for Inkling 2 Mini to serve it.

What the endpoint reports (`/v1/models`, `/health`):

| Item | Value |
|------|-------|
| Engine | TensorFold 1.3.2, CUDA, `NVIDIA GB10` |
| Context | 262,144 tokens |
| Max batch (lanes) | 8 |
| Inputs | text and image (vision) |
| Reasoning | on by default; efforts `minimal` ... `max`; `thinking_switch` true |
| Prompt cache | on |
| Resident memory | ~87 GB active (~93 GB host used, ~31 GB available) |

## Benchmarking notes

- Even with `chat_template_kwargs.enable_thinking=false` the model writes a short reasoning preamble before the answer
  (40-60 reasoning tokens on a trivial question). At the standard `max_tokens=64` the visible answer is empty, so the standard
  `mmlu_llama_ds4` settings score 0%. Passing `chat_template_kwargs={"enable_thinking":false,"reasoning_effort":"none"}`
  with `max_tokens=1024` gives usable answers.
- Run (50 questions per subject, concurrency 8):

```bash
cd lm-eval
BASE_URL=http://<inkling-host>:8010 MODEL_ID=inkling-2-mini OUT_DIR=results/inkling-2-mini \
NUM_CONCURRENT=8 MAX_TOKENS=1024 \
CHAT_TEMPLATE_KWARGS='{"enable_thinking":false,"reasoning_effort":"none"}' \
./scripts/run_mmlu_llama_ds4_generic.sh --limit 50 --foreground
```

- Throughput was measured with [`../../../sglang/recipes/radixark-qwen4-35b-a3b-nvfp4/bench-throughput.py`](../../../sglang/recipes/radixark-qwen4-35b-a3b-nvfp4/bench-throughput.py)
  with the same `reasoning_effort=none` body fields: ~57 tok/s single-stream decode, ~3.5k tok/s cold prefill (8.4k prompt tokens),
  ~125 tok/s aggregate at 4 streams and ~216 tok/s at 8.

Results and the comparison with Qwen4-35B-A3B and Qwen3.8-27B:
[`lm-eval/results/QWEN4_INKLING_VS_QWEN38_27B_REPORT.md`](../../../lm-eval/results/QWEN4_INKLING_VS_QWEN38_27B_REPORT.md).
