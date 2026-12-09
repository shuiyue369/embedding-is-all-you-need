# Convolutional Memory Activation-Code LM

Minimal PyTorch implementation of the task specification, without M2.

## Files

| File | Purpose |
|---|---|
| `config.py` | fully explicit config + ablation overrides |
| `scan.py` | grouped-conv cosine scan + live fp32 window norm |
| `processor.py` | shape-adaptive response-map CNN + PixelShuffle head |
| `model.py` | attention, memory block, gated residual, tied logits |
| `diagnostics.py` | D1-D7 definitions |
| `train.py` | fixed 2000-step protocol, logs, checkpoints, diagnostics |
| `run_ablations.sh` | A0/A4 first, then the remaining ablations |
| `summarize.py` | aggregate `runs/*/metrics.json` into tables + SVG curves |
| `tests/` | scan, processor, model, parameter-group tests |

## Run

```bash
source /root/ai-env.sh
cd /root/conv_memory_lab
python train.py --config baseline --seed 1337
```

Ablations:

```bash
python train.py --config A0 --seed 1337
python train.py --config A4 --seed 1337
bash run_ablations.sh all
```

CLI overrides are explicit, e.g.:

```bash
python train.py --config A0 --seed 1337 --override max_steps=50 --override eval_iters=8
```

## Outputs

Each run writes:

- `runs/<config>_seed<seed>/log.txt`
- `runs/<config>_seed<seed>/metrics.json`
- `runs/<config>_seed<seed>/checkpoint.pt`
- `summary.md` and `diagnostics.svg` after `python summarize.py runs`

## Fixed baseline

`n=16, N=256, C=16, m=256, s1=8, f=31, L=1`, micro batch 12, block 64,
2000 steps, AdamW 6e-4 -> 6e-5, 100 warmup steps, bf16, grad clip 1.0.
TinyShakespeare char-level, 90/10 split, vocab 65.
