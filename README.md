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

## Prompt reuse after a cut-off request

A long prompt was sent and the client disconnected during prefill, after 3, 6, 12 or 24 seconds (the engine's abort counter rose by 1 for each cut). The same prompt was then sent again in full. The table shows, for the resend, how many prompt tokens the engine served from cache and the time to its first token.

Engine settings: those listed under Reproduce below (`--hybrid-cache-checkpoints-level 3`, `--max-mamba-cache-size 80`, `--enable-cache-report`); chunked prefill was left at its default of 8,192 tokens.

| Cut after | Run 1 prompt tokens | Run 1 reused tokens | Run 1 first token of resend (s) | Run 2 prompt tokens | Run 2 reused tokens | Run 2 first token of resend (s) |
|---|---|---|---|---|---|---|
| 3 s | 136,299 | 32,768 | 25.23 | 133,475 | 32,768 | 24.32 |
| 6 s | 136,656 | 32,768 | 25.23 | 134,787 | 32,768 | 24.72 |
| 12 s | 132,580 | 49,152 | 20.42 | 131,686 | 49,152 | 20.15 |
| 24 s | 132,147 | 98,304 | 8.55 | 128,067 | 98,304 | 7.58 |

- Run 2 was a separate session on different book slices; at every cut it reused exactly the same number of tokens as run 1.
- Every reused count is a multiple of 8,192 tokens.
- The 3 s and 6 s cuts kept the same amount; the engine may keep prefilling briefly after a disconnect, which was not tested.
- Reused tokens come from the engine's cumulative cached-token counter, read before and after each resend. They are not stored in the benchmark output files; the CSV carries them as counter readings.
- Prompt tokens and first-token times are from the benchmark output (median time to first token, one request per cut, rounded to 0.01 s here; exact values in the CSV).
- Each cut was run once per run. No comparison with an uncached prompt is made here.
- A few short health-check requests reached the engine during some runs: in run 1 one of 26 tokens (whether it overlapped a timed resend was not checked), in run 2 none were counted; the engine's token counters include such requests.
- Prompts: a slice of a public Project Gutenberg book followed by one short question; the book text is not included.
- Data: `cutoff-reuse-summary.csv`.

## Energy per output token at the wall

Tokens per joule: output tokens divided by the energy the whole machine drew from the wall during the run. A higher figure means more output tokens for the same energy.

| Requests at once | Tokens per joule, run 1 | Tokens per joule, run 2 |
|---|---|---|
| 1 | 0.575 | 0.557 |
| 4 | 1.193 | 1.154 |
| 8 | 1.574 | 1.504 |
| 16 | 1.986 | 1.987 |

- Meter: a smart plug's cumulative energy counter, read right before and right after each run. It is uncalibrated, about ±2%. It measures the whole machine at the wall, idle draw included, so these are whole-system figures, not GPU-only.
- Tokens: the engine's generated-token counter over the run, finished requests only, including one warm-up request.
- A few short health-check requests reached the engine during some runs: in run 1 one of 26 tokens (during the 4-at-once run), in run 2 one of 2 tokens (during the 16-at-once run); the token totals include them.
- Counter resolution: the counter advances in steps of about 0.21 Wh (about 770 J), and every run's energy is a whole number of steps. One step is up to about 4% of a run's energy, which is of the same size as the gaps between run 1 and run 2 at 1, 4 and 8 at once.
- Run 2 was measured in separate sessions: 1 and 16 at once together, 4 and 8 at once later. Every run 2 value is within 5% of run 1. In run 2 at 4 and 8 at once, the plug was read slightly before the run began, so those two figures include a little idle energy.
- Workload: the 16 public prompts in `prompts-real-16.jsonl`, repeated: 24 requests at 1 at once, 64 at 4 and at 8, and 128 at 16. Answers ended naturally at up to 512 tokens. Temperature 0, thinking off. Engine settings as listed under Reproduce below.
- Data: `energy-summary.csv` gives tokens, joules and tokens per joule for every run.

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

Files: `README.md`, `prompts-real-16.jsonl`, `throughput-summary.csv`, `cached-curve-summary.csv`, `cutoff-reuse-summary.csv`, `energy-summary.csv`, `LICENSE`, `CITATION.cff`. Licence: CC BY 4.0.

## References

- SGLang issue 51901 (the cache mechanism): https://github.com/sgl-project/sglang/issues/51901
- SGLang hybrid cache checkpoints docs: https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints
- Hugging Face model `RadixArk/Qwen4-35B-A3B-NVFP4`, commit `7d83fac3c8f038eebf69d6373e332853fb5001a7`
- Hugging Face draft model `RadixArk/Qwen4-35B-A3B-Dflash2`, commit `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`
- Docker Hub image `lmsysorg/sglang:qwen4`, digest `sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`
