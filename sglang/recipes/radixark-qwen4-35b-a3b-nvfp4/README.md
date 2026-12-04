# Qwen4-35B-A3B (NVFP4, SGLang + DFlash2) on DGX Spark

Serve [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVIDIA ModelOpt NVFP4 build of
[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0) with SGLang on one GB10. Port **8000**, API model id **`qwen4-35b-a3b`**.

Qwen4-35B-A3B is a native multimodal MoE: 35B total / ~3B active, 256 experts (8 routed + 1 shared), hybrid Gated DeltaNet + sparse
attention (QSA), 20B n-gram (PLE) embedding table, MTP head, native context **1,048,576**. Thinking is on by default
(`enable_thinking=false` or `reasoning_effort=off` to disable).

Tested 2026-12-04, the day after release, on a DGX Spark (GB10, ~121 GiB UMA), SGLang `0.5.24.dev1` (image `lmsysorg/sglang:qwen4`).

## Which serving stack

| Stack | Status on GB10 (2026-12-04) |
|-------|-----------------------------|
| TensorFold | Not yet: Qwen4-35B-A3B support is still open upstream (CUDA engine and TFQ5 issues). |
| SGLang + NVFP4 | **Works**, official cookbook has a DGX Spark profile. This recipe. |
| llama.cpp (Unsloth GGUF) | Supported upstream (mainline); not tried here, SGLang was faster to bring up. |

## Memory

| Item | Size |
|------|------|
| NVFP4 checkpoint | ~47 GB on disk (~44 GiB incl. ~19 GiB PLE table) |
| Draft (`RadixArk/Qwen4-35B-A3B-Dflash2`, BF16) | ~0.8 GB |
| Used UMA during MMLU + benches | ~91-93 GB of 121 GiB, ~32 GB `available` at peak |

`--mem-fraction-static 0.65` is the cookbook value for NVFP4 on Spark. `--no-ple-offload-embedding` keeps the PLE table in unified memory.

## Run

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2       # only for the DFlash2 variant
docker pull lmsysorg/sglang:qwen4

./start-dflash2.sh      # DFlash2 block-8 drafter (fastest here)
# or
./start-mtp.sh          # in-checkpoint MTP head (NEXTN 3/1/4)
./stop.sh
```

First start takes ~10 min (weight load, FlashInfer autotune, CUDA-graph capture). The scripts set `HF_HUB_OFFLINE=1`, so download first.
Env knobs: `CTX` (default 262144), `MEMFRAC` (0.65), `PARALLEL` (8), `PORT` (8000), `EXTRA_ARGS`.
No API key is set. Stop other `:8000` servers first. Containers use `--restart no`.

| Flag | Value |
|------|-------|
| `--tp 1`, `--context-length` | 1, 262144 (native is 1,048,576, longer untested here) |
| `--max-running-requests` | 8 |
| Attention | QSA (`--qsa-indexer-dtype fp8_e4m3`), FlashInfer GDN prefill and decode, `--mamba-ssm-dtype bfloat16` |
| Speculation | DFlash2: `--speculative-algorithm DFLASH`, draft BF16 KV, block verification, block size 8. MTP: `NEXTN 3/1/4` |
| Parsers | `--reasoning-parser qwen4 --tool-call-parser qwen4` |

The DFlash2 draft card carries no licence; check it before commercial use.

## Smoke test

```bash
curl -s http://127.0.0.1:8000/v1/models | jq '.data[].id'
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "What is 19 times 23? Reply with the number only."}],
  "max_tokens": 300, "temperature": 0
}' | jq -r '.choices[0].message.content'
```

Images work through `image_url` content parts (checked with a red square containing a blue circle: described correctly).

## Throughput (ad hoc, streaming client, thinking off, greedy, 256 output tokens, median)

| | MTP (NEXTN 3/1/4) | **DFlash2 (default)** |
|--|--:|--:|
| Decode, 1 stream | 46.9 tok/s | **65.9 tok/s** |
| Decode aggregate, 4 streams (sum of per-stream rates) | 150.3 tok/s | **160.7 tok/s** |
| Decode aggregate, 8 streams | 231.4 tok/s | **254.0 tok/s** |
| Cold prefill (~8.2k prompt tokens) | ~3.8k tok/s (measured at 12.9k tokens) | ~3.3k tok/s |
| MTP/draft acceptance length (prose, 1 stream) | ~2.4 | n/a (card: ~3-5.5 by task) |

Throughput client: [`bench-throughput.py`](./bench-throughput.py) (stdlib only: `python3 bench-throughput.py http://<host>:8000 qwen4-35b-a3b --extra '{"chat_template_kwargs":{"enable_thinking":false}}'`). It sends a hash-map explanation
prompt (decode), unique random-word prompts (prefill, cache cold; `--prefill-words 1650` gives ~8k tokens on this tokenizer) and N threads of two alternating prompts (aggregate). Client ran on a
different machine on the LAN. Decode on prose is a conservative figure for speculative decoding; code decodes faster.

## Accuracy

`mmlu_llama_ds4` (same task and settings as the Qwen3.8-27B recipes): **82.10% ± 0.31%**, see
[`../../../lm-eval/results/QWEN4_INKLING_VS_QWEN38_27B_REPORT.md`](../../../lm-eval/results/QWEN4_INKLING_VS_QWEN38_27B_REPORT.md).
