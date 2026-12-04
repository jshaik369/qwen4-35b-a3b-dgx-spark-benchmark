# Qwen4-35B-A3B on one NVIDIA DGX Spark: cached long prompts and output token throughput

We measured Qwen4-35B-A3B in NVFP4 format (NVIDIA 4-bit floating point) with the DFlash2 draft model for speculative decoding. We served it with SGLang (engine image pinned by its digest in References) on one NVIDIA DGX Spark (GB10 Grace Blackwell Superchip, 128 GB unified memory, 20 Arm CPU cores) and measured on 4 Dec 2026.

## Cached long prompt

Time to first token (TTFT) for one prompt: a cold request (nothing cached), then five repeats. Concurrency limit 1.

| Prompt | Prompt tokens | Cold TTFT (s) | Repeat TTFT, median of 5 (s) |
|---|---|---|---|
| 32k | 33,693 | 7.587 | 0.129 |
| 64k | 68,455 | 15.726 | 0.138 |
| 100k | 104,251 | 24.404 | 0.124 |
| 131k | 126,843 | 30.076 | 0.130 |
| 160k | 162,839 | 39.474 | 0.155 |
| 200k | 202,150 | 49.848 | 0.169 |

- Method: the benchmark tool that ships with SGLang, TTFT by its clock; public-domain book text cut to size, then one trailing question; the request settings of these runs were not stored.
- Engine settings: `--hybrid-cache-checkpoints-level 3`, `--max-mamba-cache-size 80`, `--mem-fraction-static 0.53`.

## Output token throughput

Output token throughput is total output tokens divided by run duration. TTFT is the time from request to first streamed token. TPOT (time per output token) is (latency minus TTFT) divided by (output tokens minus 1). TTFT and TPOT are medians over 16 requests.

| Concurrency | Run | Run time (s) | Output tokens | Throughput (tokens/s) | Median TTFT (ms) | Median TPOT (ms) |
|---|---|---|---|---|---|---|
| 1 | run 1 | 97.82 | 7,270 | 74.32 | 114.7 | 12.31 |
| 1 | run 2 (repeat, separate session) | 98.77 | 7,247 | 73.38 | 115.3 | 12.36 |
| 2 | run 1 | 63.36 | 7,411 | 116.96 | 166.2 | 14.98 |
| 2 | run 2 (repeat, separate session) | 64.43 | 7,347 | 114.03 | 167.0 | 14.37 |
| 4 | run 1 | 43.31 | 7,274 | 167.94 | 199.1 | 21.04 |
| 4 | run 2 (repeat, separate session) | 44.99 | 7,380 | 164.05 | 202.2 | 20.78 |
| 8 | run 1 | 31.45 | 7,284 | 231.59 | 233.1 | 28.04 |
| 8 | run 2 (repeat, separate session) | 32.46 | 7,321 | 225.53 | 234.6 | 26.64 |
| 16 | run 1 | 26.23 | 7,407 | 282.39 | 578.7 | 38.18 |
| 16 | run 2 (repeat, separate session) | 26.11 | 7,317 | 280.22 | 312.2 | 39.56 |

- Method: 16 short prompts (`prompts-real-16.jsonl`), at most 512 output tokens each; real token counts, because streaming included usage; repeats in a separate session; the machine also served occasional requests from other clients.

## What we learned

- With the three cache settings above in use, the repeats returned their first token in 0.124 to 0.169 s against 7.587 to 49.848 s cold; the settings were changed together and not tested one at a time.
- Count real output tokens: at concurrency 16 the 16 answers totalled 7,407 tokens (run 1), not the 8,192 requested maximum, so a speed computed from the requested length would be about 11% too high (8,192 / 7,407 = 1.106).

## Reproduce

Image, models and commits: see References.

Host, port and folder paths are left out or shown as placeholders; nothing else is changed.

Server flags (after `python3 -m sglang.launch_server`):

```
--model-path <model folder> --served-model-name qwen4-35b-a3b --trust-remote-code --tp 1 --mem-fraction-static 0.53 --max-running-requests 16 --no-ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --reasoning-parser qwen4 --tool-call-parser qwen4 --speculative-algorithm DFLASH --speculative-draft-model-path <draft folder> --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification --hybrid-cache-checkpoints-level 3 --max-mamba-cache-size 80 --enable-cache-report --enable-metrics
```

Benchmark command of the repeats, once per concurrency N (1, 2, 4, 8, 16):

```
python3 -m sglang.benchmark.serving --backend sglang-oai-chat --model qwen4-35b-a3b --tokenizer <model folder> --dataset-name custom --dataset-path prompts-real-16.jsonl --num-prompts 16 --sharegpt-output-len 512 --seed 42 --temperature 0 --disable-ignore-eos --extra-request-body '{"chat_template_kwargs":{"enable_thinking":false},"stream_options":{"include_usage":true}}' --max-concurrency N --output-file <result file>
```

Files: `README.md`, `prompts-real-16.jsonl`, `throughput-summary.csv`, `cached-curve-summary.csv`, `LICENSE`, `CITATION.cff`. Licence: CC BY 4.0.

## References

- SGLang issue 51901 (the cache mechanism): https://github.com/sgl-project/sglang/issues/51901
- SGLang hybrid cache checkpoints docs: https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints
- Hugging Face model `RadixArk/Qwen4-35B-A3B-NVFP4`, commit `7d83fac3c8f038eebf69d6373e332853fb5001a7`
- Hugging Face draft model `RadixArk/Qwen4-35B-A3B-Dflash2`, commit `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`
- Docker Hub image `lmsysorg/sglang:qwen4`, digest `sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`
