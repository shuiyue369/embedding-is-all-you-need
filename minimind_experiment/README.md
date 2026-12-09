# MiniMind 200M-token model comparison

Seven formal arms (the first six were completed earlier and are not retrained):

1. `transformer_baseline` — standard 12-layer / d=1024 decoder-only Transformer.
2. `semantic_conv_d8` — semantic convolutional width pyramid, b=128.
3. `semantic_conv_d16` — same block, b=64.
4. `semantic_conv_d8_iso_param` — staged repeats `[2,2,6,2]`, 12 layers, body/readout 128, ~164.9M params (baseline-matched).
5. `semantic_conv_d8_deep24` — staged repeats `[1,1,1,21]`, 24 layers, body/readout 128, 21 blocks at the cheap 128-dim tail.
6. `semantic_conv_d8_gradual8` — staged repeats `[2,2,2,2]`, 8 layers, body/readout 128; input widths `[1024,1024,512,512,256,256,128,128]`.
7. `conv_compression_transformer` — 12 blocks, 4 each at 1024/512/256, 16 heads, per-head V feature convolution, SwiGLU MLP, trunk compression 1024→512→256→128.

## Files

- `model.py` — RMSNorm, RoPE, causal SDPA, SwiGLU, baseline blocks, pyramid blocks, MAC estimator, layer tables, correctness checks.
- `data.py` — streaming MiniMind JSONL -> BOS + text + EOS -> deterministic split -> packed uint16/uint32 blocks; SHA256 metadata; split manifest.
- `train.py` — training, validation, checkpoint/resume, sample generation, batch-size scan, run summaries.
- `benchmark.py` — cross-run checksum check, `summary.csv`, `training_speed.csv`, `batch_scan.csv`, four validation-loss plots, speed plots.
- `requirements.txt`

## Environment

```bash
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs   # tokenizers + numpy on this server
python -V                            # 3.12.11
# torch 2.13.0+cu132, CUDA True, RTX 4090 24GB, bf16 True
```

## Data

The already-prepared data is in `data/prepared`:

- train: 329,172,600 tokens / 321,144 packed blocks
- val: 3,322,025 tokens / 3,241 packed blocks
- vocab 6400, uint16, BOS=EOS=`<|endoftext|>` (id 0)
- split: raw sample index % 100 == 0 -> validation, fixed in `split_manifest.json`
- packing: contiguous stream, blocks of 1025 tokens, final partial block dropped
- train SHA256: `e7b17e9e03a6253e8c1ec82d3e4addec09d8b0a2ce15f6dbe2289d7cc50364c4`
- val SHA256: `8c6d5d5d7c49573c487ec565c9468b1cb1b8f019315f6e866c4e93a44a13aa71`

Rebuild from scratch:

```bash
python data.py prepare \
  --data_path dataset/pretrain_t2t.jsonl \
  --tokenizer_path data/tokenizer.json \
  --out_dir data/prepared \
  --context_length 1024 --val_every 100
python data.py verify --prepared_dir data/prepared
```

`pretrain_hq.jsonl` is accepted as the legacy fallback name.

## Model budgets

| model | params | forward MAC / 1024-token sequence | ratio vs baseline |
|---|---:|---:|---:|
| transformer_baseline | 164,914,176 | 187,904,819,200 | 1.0000x |
| semantic_conv_d8 | 85,990,528 | 93,676,240,896 | 0.4985x |
| semantic_conv_d16 | 80,260,160 | 85,663,547,392 | 0.4559x |
| semantic_conv_d8_iso_param | 164,894,848 | 182,517,497,856 | 0.9713x |
| semantic_conv_d8_deep24 | 96,423,040 | 110,793,719,808 | 0.5896x |
| semantic_conv_d8_gradual8 | 151,386,240 | 164,394,958,848 | 0.8749x |
| conv_compression_transformer | 79,839,680 | 105,114,501,120 | 0.5594x |

MAC is an analytical forward estimate; it ignores RMSNorm, RoPE, softmax, GELU and bias adds. It is not a hardware FLOP counter.

The three arms are intentionally not parameter-matched: the baseline has 164.9M parameters, d8 86.0M, d16 80.3M. The two pyramid arms use 49.9% / 45.6% of the baseline forward MAC. **A higher validation loss for d8/d16 is therefore expected and is not by itself a failure**; the meaningful comparison is loss versus forward MAC, parameters, pure training time and end-to-end time, plus the token/MAC/time needed to cross the same loss thresholds. Conversely, lower cost alone does not prove the cheaper model is better.


## Checks

```bash
python train.py --check_all --prepared_dir data/prepared
```

This checks all three schedules, QKV input width D_l, compressed block hand-off, 128/64 final states, causal conv formula, causal attention and the end-to-end future-leak test.

## Smoke tests (20 optimizer steps)

```bash
bash run_smoke.sh
```

Equivalent single command:

```bash
python train.py --model semantic_conv_d8 --smoke --smoke_steps 20 \
  --micro_batch_size 16 --grad_accumulation 1 \
  --out_dir runs_smoke --run_name smoke_semantic_conv_d8 --gen_tokens 40
```

## Batch-size scan

The effective batch is always 16 sequences x 1024 tokens = 16,384 tokens/step.
Only the microbatch split changes:

```bash
python train.py --model transformer_baseline --batch_scan 4,8,16 --scan_steps 8 --out_dir runs
python train.py --model semantic_conv_d8      --batch_scan 4,8,16 --scan_steps 8 --out_dir runs
python train.py --model semantic_conv_d16     --batch_scan 4,8,16 --scan_steps 8 --out_dir runs
python benchmark.py --runs_dir runs --out_dir runs
```

Measured on this server (8 timed steps after 2 warmup steps):

| model | micro 4 / accum 4 | micro 8 / accum 2 | micro 16 / accum 1 | peak at best |
|---|---:|---:|---:|---:|
| transformer_baseline | 74,767 tok/s | 70,502 tok/s | 63,365 tok/s | 5,939 MB |
| semantic_conv_d8 | 79,125 tok/s | 111,129 tok/s | 121,450 tok/s | 8,129 MB |
| semantic_conv_d16 | 74,361 tok/s | 112,939 tok/s | 124,476 tok/s | 7,054 MB |
| semantic_conv_d8_iso_param | 62,391 tok/s | 69,664 tok/s | 72,295 tok/s | 12,724 MB |
| semantic_conv_d8_deep24 | 40,793 tok/s | 72,052 tok/s | 99,293 tok/s | 11,157 MB |
| semantic_conv_d8_gradual8 | 71,094 tok/s | 80,967 tok/s | 81,632 tok/s | 10,647 MB |

The formal runs therefore use micro 4/accum 4 for the baseline and micro 16/accum 1 for both pyramids. This changes only the microbatch grouping, not data order, optimizer-step sequence count, or optimization hyperparameters.

## Formal training commands

```bash
python train.py --model transformer_baseline --micro_batch_size 4  --grad_accumulation 4 --out_dir runs --run_name transformer_baseline
python train.py --model semantic_conv_d8      --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8
python train.py --model semantic_conv_d16     --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d16
python train.py --model semantic_conv_d8_iso_param --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_iso_param
python train.py --model semantic_conv_d8_deep24 --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_deep24
python train.py --model semantic_conv_d8_gradual8 --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_gradual8
python train.py --model conv_compression_transformer --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name conv_compression_transformer
```

Or `bash run_formal.sh`.

Budget: 200,000,000 target tokens, 16,384 tokens/step, `max_steps = 12,207`, actual 199,999,488 tokens, remainder 512 tokens (less than one full step).

## Resume

```bash
python train.py --model transformer_baseline --resume runs/transformer_baseline/resume.pt \
  --micro_batch_size 4 --grad_accumulation 4
```

The checkpoint stores model, optimizer, scaler, scheduler state, step, tokens, next block, Python/NumPy/Torch/CUDA RNG, full config and data checksums. `resume.pt` is written atomically every 1,000 steps. On resume, metrics after the checkpoint step are truncated and the next block is derived from `step*16`, so data is neither repeated nor skipped.

## Summary and plots

```bash
python benchmark.py --runs_dir runs --out_dir runs
```

Outputs: `runs/summary.csv`, `runs/training_speed.csv`, `runs/batch_scan.csv`, `runs/thresholds.csv`, and validation-loss plots vs tokens / forward MAC / pure time / end-to-end time, plus `training_speed.png` and `training_speed_vs_micro_batch.png`.

`e2e_sec` includes step-0 evaluation, all validation and checkpoint saves. It starts after data/model setup and excludes final sample generation and initial data checksum verification. Pure training time excludes validation, checkpoint I/O and sample generation.

## OOM policy

Only adjust microbatch and gradient accumulation, keeping 16 sequences/step:

```bash
--micro_batch_size 2 --grad_accumulation 8
# or
--micro_batch_size 1 --grad_accumulation 16
```

Do not reduce model width, context length, layers, or the 200M token budget. Activation checkpointing is optional with `--activation_checkpoint`; if used, record it in the comparison because it changes the speed.
