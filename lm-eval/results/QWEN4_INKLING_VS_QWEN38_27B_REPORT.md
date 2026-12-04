# Qwen4-35B-A3B and Inkling 2 Mini vs Qwen3.8-27B on DGX Spark

Generative MMLU (`mmlu_llama_ds4`, five-shot, non-thinking sampling temperature 0.7 / top-p 0.8 / top-k 20, same task, system prompt and extraction as the Qwen3.8-27B reports), plus ad-hoc serving throughput. All on one DGX Spark (GB10) per model, run 2026-12-04.

## Quality (MMLU, higher is better)

### Full suite (14,042 questions)

| Model | Quant / runtime | MMLU | Valid extractions | Wall time |
|-------|-----------------|-----:|------------------:|----------:|
| Qwen4-35B-A3B (3B active) | NVFP4, SGLang 0.5.24 + DFlash2 | **82.10% ± 0.32** | 13,882/14,042 | 25 min |
| Qwen3.8-27B (dense) | FP8, vLLM 0.27.1, MTP-3 | **84.48% ± 0.29** | 14,031/14,042 | 7.2 h |
| Qwen3.8-27B (dense) | UD-Q8_K_XL GGUF, llama.cpp CUDA 13, MTP | **83.50% ± 0.30** | 14,033/14,042 | 3.9 h |
| Inkling 2 Mini | TensorFold 1.3.2 (CUDA) | not run in full (see below) | | |

Qwen3.8-27B rows are the published numbers from [`QWEN3.8_27B_QUANT_REPORT.md`](QWEN3.8_27B_QUANT_REPORT.md). Wall times are not comparable: different runtimes, speculative decoding, prefix caching and concurrency.

### Like-for-like subset (first 50 questions of each of the 57 subjects, 2,850 questions)

A full Inkling run was projected at more than 9 hours (it always emits a short reasoning preamble, see Methodology), so Inkling was scored on `lm-eval --limit 50`. Qwen4 was scored on exactly the same questions from its full-run samples (`scripts/score_mmlu_ds4_samples.py --limit 50`, which equals `--limit 50`).

| Model | MMLU (n=2,850) | Humanities | Other | Social sci. | STEM | Invalid |
|-------|---------------:|-----------:|------:|------------:|-----:|--------:|
| Qwen4-35B-A3B | **82.28% ± 0.72** | 80.92% | 82.62% | 85.67% | 80.84% | 29 |
| Inkling 2 Mini | **86.84% ± 0.63** | 83.38% | 84.62% | 88.17% | 89.89% | 154 |

Standard error on 2,850 questions is about ±0.7 points, so differences under about 1.5 points are noise. The Qwen3.8-27B runs did not keep per-question samples in the repo, so no like-for-like subset score is available for them; compare them to Qwen4 on the full-suite table.

### Domain scores, full suite

| Domain | Qwen4-35B-A3B | Qwen3.8-27B FP8 | Qwen3.8-27B GGUF Q8 |
|--------|--------------:|----------------:|--------------------:|
| Humanities | 76.00% | 80.49% | 79.55% |
| Other | 85.19% | 86.03% | 84.74% |
| Social sciences | 88.59% | 90.93% | 90.71% |
| STEM | 81.83% | 82.59% | 81.13% |
| **Overall** | **82.10%** | **84.48%** | **83.50%** |

## Throughput (ad hoc client, streaming, thinking off, greedy, 256 output tokens, median)

| | Qwen4-35B-A3B (SGLang, DFlash2) | Qwen4-35B-A3B (SGLang, MTP) | Inkling 2 Mini (TensorFold) | Qwen3.8-27B FP8 / GGUF |
|--|--:|--:|--:|--:|
| Decode, 1 stream | **65.9** tok/s | 46.9 | 57.4 | not published |
| Prefill, ~8k prompt, cold | **3317** tok/s (8,205 tok) | 3821 (12,860 tok) | 3530 (8,367 tok) | not published |
| Aggregate decode, 4 streams | **160.7** tok/s | 150.3 | 125.1 | not published |
| Aggregate decode, 8 streams | **254.0** tok/s | 231.4 | 215.8 | not published |

The Qwen3.8-27B FP8 and GGUF recipes in this repo do not publish tok/s. For scale, the sibling NVFP4 + MTP K=3 dense 27B recipe reports about 28 tok/s at one stream and about 83 tok/s at 8 streams ([`r0b0tlab-qwen3.8-27b-nvfp4-mtp-sm121`](../../vllm/recipes/r0b0tlab-qwen3.8-27b-nvfp4-mtp-sm121/README.md)); a dense 27B decodes much slower than a 3B-active MoE on the same memory bandwidth.
Aggregate = sum of per-stream decode rates (the same definition sparkDash uses). Qwen4 numbers are from the recipe README; the MTP prefill figure was taken at a longer prompt than DFlash2.

## Methodology differences

- **Qwen4-35B-A3B**: identical task, prompt, sampling, `max_tokens=64` and concurrency 8 as the 27B runs, thinking off (`enable_thinking=false`). Prefix (radix) cache was on, which helps the shared five-shot prefixes and shortens wall time.
- **Inkling 2 Mini**: the same task and prompt, but Inkling cannot be scored at the standard `max_tokens=64`. It emits a reasoning preamble even with `enable_thinking=false` (typically 40-60 reasoning tokens), so at 64 tokens the visible answer is empty and every response is invalid (0% on a 171-question smoke test). It was therefore run with `max_tokens=1024` and `reasoning_effort=none` (via `chat_template_kwargs`), concurrency 8, on the 50-per-subject subset. Its numbers include whatever reasoning it did before answering; the 27B and Qwen4 runs did not reason.
- Inkling was benchmarked at its running endpoint only (no restart or config change), at moderate concurrency, with host memory watched.
- Throughput client ran on another machine on the LAN; per-model concurrency and speculative decoding differ (DFlash2 vs MTP vs none).
- Quantisation differs: Qwen4 NVFP4 (with FP8 n-gram table), Qwen3.8-27B FP8 and Q8, Inkling as served by TensorFold (not recorded here).

## Conclusion

- **Quality**: Qwen4-35B-A3B scores 82.10% on the full MMLU suite, 2.4 points below Qwen3.8-27B FP8 (84.48%) and 1.4 points below the Q8 GGUF (83.50%). It is weakest on humanities (76.0%). On the shared 2,850-question subset Inkling 2 Mini scores 86.84% against Qwen4's 82.28%.
- **Speed**: with only 3B active parameters Qwen4 decodes at about 65.9 tok/s single-stream and 254.0 tok/s over 8 streams, with ~3.3k tok/s prefill. Inkling 2 Mini is close (57.4 tok/s single, 215.8 tok/s over 8). Both are well ahead of the ~28 tok/s single-stream the dense Qwen3.8-27B NVFP4 sibling recipe reports (the FP8 and GGUF recipes publish no tok/s).
- **Cost of the quality gap**: the full MMLU run took ~25 minutes on Qwen4 against ~4 h (GGUF) and ~7 h (FP8) for the 27B recipes, for a 1.4-2.4 point lower score.
- **Caveats**: single benchmark (MMLU, knowledge), non-thinking mode only, one day after release (early kernels, DFlash2 draft has no stated licence). Inkling's subset score is not directly comparable with full-suite numbers and carries its reasoning preamble.

## Recipes and artifacts

- Qwen4 recipe: [`../../sglang/recipes/radixark-qwen4-35b-a3b-nvfp4/`](../../sglang/recipes/radixark-qwen4-35b-a3b-nvfp4/)
- Inkling recipe notes: [`../../tensorfold/recipes/inkling-2-mini/`](../../tensorfold/recipes/inkling-2-mini/)
- Runner: `scripts/run_mmlu_llama_ds4_generic.sh`; subset scorer: `scripts/score_mmlu_ds4_samples.py`; this report: `scripts/write_qwen4_inkling_report.py`
- Results: `results/qwen4-35b-a3b-nvfp4-sglang/`, `results/inkling-2-mini/` (compact `results_*.json`; samples are gitignored)
