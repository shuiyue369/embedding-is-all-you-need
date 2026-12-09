# memory_shakespeare

Two character-level causal language models trained on TinyShakespeare with
near-identical parameter budgets:

| | BaselineGPT | MemoryGPT |
|---|---|---|
| token embedding | 65 x 128 = 8,320 | 65 x 64 = 4,160 |
| position embedding | 64 x 128 = 8,192 | 64 x 64 = 4,096 |
| attention (per layer) | 4 x 128^2 = 65,536 | 4 x 64^2 = 16,384 |
| layers | 4 | 14 |
| token-level nonlinearity | FFN 128 -> 512 -> 128 | 196 x 196 memory + 41 x 41 readout |
| LayerNorm weights | 4 x 256 + 128 = 1,152 | 29 x 64 = 1,856 |
| per-layer gates | - | 14 x gamma |
| global gates | - | eta_attn, eta_mem |
| **total** | **804,096** | **800,862** |

The 3,234-parameter gap (0.40 %) is structural: with the specified geometry the
memory-module size jumps from 40,097 to 40,490 parameters per layer when m goes
from 196 to 197, so 804,096 cannot be hit exactly. m = 196 is the exact tiling
of the memory (196 = 8 + 4 x 47, no wasted rows) and is the closest choice.

The parameter count is measured with
`sum(p.numel() for p in model.parameters())`, i.e. **position embedding is
included** (deliberately not nanoGPT's `get_num_params()` convention).

The experiment aligns parameters only. It does **not** align FLOPs, wall-clock
time or memory.

## Models

### BaselineGPT (nanoGPT small Shakespeare configuration)

    x = tok_emb(idx) + pos_emb(pos)
    x = x + CausalMHA(LN1(x))
    x = x + FFN(LN2(x))            # 128 -> 512 -> 128, GELU(exact)
    x = LN_f(x)
    logits = x @ tok_emb.weight.T  # tied head, no bias, no dropout

Four layers, four heads (head_dim 32), pre-LayerNorm with eps 1e-5 and no
LayerNorm bias, all Linear layers without bias, attention through
`F.scaled_dot_product_attention(..., is_causal=True)`.

### MemoryGPT (small activation code + convolutional memory)

    x = tok_emb(idx) + pos_emb(pos)
    U = x + eta_attn * CausalMHA(LN1(x))          # d = n^2 = 64, 4 heads x 16
    R = ConvMemory(LN2(U))                        # per token, no cross-token mixing
    x = U + eta_mem * gamma_l * R                 # gamma_l init 0.1, eta_mem init 1.0
    x = LN_f(x)
    logits = x @ tok_emb.weight.T

Per token (`z` in R^64 reshaped to 8 x 8), the memory matrix M1 is the
**image** and the activation code is the **filter** that scans it:

    M1: 196 x 196 learned memory image (per layer)
    code 8 x 8 scanned over M1 with stride 4   -> 48 x 48 response map
        s = floor((196 - 8) / 4) + 1 = 48
    H = GELU(response, exact)
    readout: 41 x 41 learned kernel, valid conv -> 8 x 8
        r = s - n + 1 = 41
    R = out.view(64)

Both convolutions are exact correlations; they are evaluated as im2col matrix
products (`F.unfold` + matmul), which is the same arithmetic as
`F.conv2d` and is verified against a literal per-token `F.conv2d`
reference in the tests.

The attention only ever sees `[B, T, 64]`; the 48 x 48 response map is
created per token and never participates in attention or cross-token mixing.

## Data

`data/tinyshakespeare/input.txt`, read as UTF-8, character-level tokenizer
(`chars = sorted(list(set(text)))`, which gives 65 symbols for the standard
file), contiguous 90 / 10 split, `block_size = 64`, targets shifted by one.

Each optimizer step draws **12 start indices at once** from an independent
`torch.Generator` (`data_seed = 1337`), so both models see exactly the same
sequences in the same order:

* BaselineGPT runs them as one batch of 12;
* MemoryGPT runs 12 micro-batches of 1 (gradient accumulation).

Validation uses a separate generator (`validation_seed = 2025`) to pre-sample
20 groups x 12 sequences once; every evaluation scores all 240 sequences with
equal weight.

## Training recipe (identical for both models)

`max_steps = 2000`, AdamW, `lr = 1e-3` with 100-step linear warmup and cosine
decay to `1e-4`, `betas = (0.9, 0.99)`, `eps = 1e-8`, `weight_decay = 0.1`
(only on `ndim >= 2` parameters), gradient clipping at 1.0, FP32 weights with
FP16 autocast and a `GradScaler`, cross entropy computed in FP32.

MemoryGPT wraps every block in `torch.utils.checkpoint.checkpoint(...,
use_reentrant=False)` during training. Evaluation and generation run without
checkpointing.

## Results (2000 steps, this machine)

See `REPORT.md` for the full write-up. Summary:

| | BaselineGPT | MemoryGPT |
|---|---|---|
| params | 804,096 | 800,862 |
| best val loss | 1.9055 | 1.9070 |
| val perplexity | 6.723 | 6.733 |
| wall clock | 20.9 s | 60.8 min |
| peak allocated | 42.1 MB | 77.3 MB |

The two models tie on validation loss at this budget; the memory-module gates
(\gamma, eta_attn, eta_mem) move away from their initial values and the memory
matrices receive dense, finite gradients.

## Install

    pip install -r requirements.txt

## Run the tests

    python -m pytest -q

## Train

    python train.py --model_type baseline --data_path data/tinyshakespeare/input.txt --run_name baseline
    python train.py --model_type memory   --data_path data/tinyshakespeare/input.txt --run_name memory

Outputs go to `runs/<run_name>/`: `config.json`, `tokenizer.json`,
`metrics.jsonl`, `best.pt`, `last.pt`.

## Generate

    python generate.py --checkpoint runs/baseline/best.pt --prompt "ROMEO:" --num_tokens 500
    python generate.py --checkpoint runs/memory/best.pt   --prompt "ROMEO:" --num_tokens 500

Samples are written to `runs/<run_name>/generated.txt`.

## Notes

* Both models assert their exact parameter count at construction time and the
  difference is printed (3,234 parameters, 0.40 %).
* MemoryGPT is not a replacement for attention: every layer still performs
  causal multi-head self-attention over the small activation code. The memory
  module only replaces the FFN.
* Initialisation: embeddings N(0, 0.02), attention QKV N(0, 0.02), residual
  projections (attention `c_proj` and the FFN `c_proj`) N(0, 0.02/sqrt(2L)),
  M1 N(0, 1/n), M2 N(0, 1/r), LayerNorm weights = 1, gamma = 0.1,
  eta_attn = eta_mem = 1.0.
* No part of the architecture may be shrunk to make it faster; m, n_layer and
  the effective batch size are fixed by the experiment definition.