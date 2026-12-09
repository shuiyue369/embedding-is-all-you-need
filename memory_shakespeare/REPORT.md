# REPORT — TinyShakespeare: BaselineGPT vs MemoryGPT

Run date: 2026-11-16, ~03:32–04:33 local time. Both models trained from scratch,
2000 optimizer steps, identical data order and schedule.

## 1. Headline

| | BaselineGPT | MemoryGPT |
|---|---|---|
| parameters | **804,096** | **800,862** (-3,234, -0.40 %) |
| best val loss | **1.9055** @ step 1999 | **1.9070** @ step 1999 |
| final val loss | 1.9055 | 1.9070 |
| val perplexity | 6.723 | 6.733 |
| wall clock (2000 steps) | 20.9 s | 3,647.8 s (60.8 min) |
| tokens/s | ~74,500 | ~421 |
| peak allocated VRAM | 42.1 MB | 77.3 MB |
| peak reserved VRAM | 48.0 MB | 84.0 MB |

The two models are **statistically tied on validation loss** (+0.0015 nats,
+0.08 %, i.e. +0.15 % relative perplexity) despite the MemoryGPT block being a
completely different token-wise operator (a 196 x 196 memory image scanned by
the 8 x 8 activation code). No NaN, no inf, no OOM, gradients finite throughout.

**The allocation study (section 7) then found a much better configuration.**
Same budget and same depth (4 layers) but a wider code (d = 196): n=14, m=199,
804,738 parameters reaches **val 1.7439** (ppl 5.72) after 2000 steps, i.e.
**0.162 better than the baseline** and 0.163 better than the deployed
14-layer n=8 model. At this budget the model wants width, not depth and not a
large memory matrix.

MemoryGPT is ~100x slower per step on this laptop GPU because the step is split
into 12 micro-batches of 1 with activation checkpointing over 14 layers; the
GPU is only ~36 % utilised (it is launch-overhead bound), so this is a
wall-clock cost of the protocol, not a FLOP comparison.

## 2. Parameters (measured with sum(p.numel() for p in model.parameters()))

| | BaselineGPT | MemoryGPT |
|---|---|---|
| token embedding | 65 x 128 = 8,320 | 65 x 64 = 4,160 |
| position embedding | 64 x 128 = 8,192 | 64 x 64 = 4,096 |
| attention | 4 x 4 x 128^2 = 262,144 | 14 x 4 x 64^2 = 229,376 |
| token-level module | 4 x 8 x 128^2 = 524,288 (FFN) | 14 x (196^2 + 41^2) = 561,358 (memory) |
| LayerNorm | 1,152 | 1,856 |
| gamma | - | 14 |
| global gates | - | 2 |
| **total** | **804,096** | **800,862** |

The 3,234-parameter gap is structural: with stride 4 and the geometric constraint
`r = (m - n) // 4 + 1 - n + 1`, the memory-module size jumps from 40,097 to
40,490 parameters per layer when m goes from 196 to 197, so 804,096 cannot be
hit exactly. m = 196 tiles the memory exactly (196 = 8 + 4 x 47).

## 3. Training setup (identical for both)

* data: TinyShakespeare, UTF-8, char-level, vocab 65, contiguous 90/10 split
  (1,003,854 / 111,540 tokens)
* block 64, effective batch 12 sequences (768 positions) per step, 2000 steps
  = 1,536,000 tokens
* AdamW: lr 1e-3 with 100-step linear warmup then cosine to 1e-4,
  betas (0.9, 0.99), eps 1e-8, weight decay 0.1 on ndim >= 2 params only,
  gradient clipping 1.0
* FP32 weights, FP16 autocast + GradScaler, cross entropy in FP32
* seeds: model 1337, data 1337, validation 2025; validation = 20 groups x 12
  sequences, pre-sampled once, all 240 sequences weighted equally
* MemoryGPT: 12 micro-batches of 1 with gradient accumulation, activation
  checkpointing (`use_reentrant=False`) on every block during training only

## 4. Validation loss over training

| step | BaselineGPT | MemoryGPT | delta (memory - base) |
|---|---|---|---|
| 0 | 4.1771 | 4.1782 | +0.0011 |
| 250 | 2.4227 | 2.4372 | +0.0145 |
| 500 | 2.3104 | 2.2833 | -0.0271 |
| 750 | 2.1691 | 2.1597 | -0.0094 |
| 1000 | 2.0718 | 2.0613 | -0.0105 |
| 1250 | 2.0165 | 2.0037 | -0.0128 |
| 1500 | 1.9598 | 1.9520 | -0.0078 |
| 1750 | 1.9288 | 1.9236 | -0.0052 |
| 1999 | 1.9055 | 1.9070 | +0.0015 |

MemoryGPT is slightly ahead from step 500 to 1750 and the baseline edges back at
the very end; the two curves cross twice. Under one seed this is noise-level.

![validation curves](runs/compare_val.png)

## 5. Generated samples (best.pt, prompt "ROMEO:", T = 1.0, 500 tokens)

BaselineGPT (`runs/baseline/generated.txt`):

    ROMEO:
    You beforkince?

    SOROLOUS:
    Were is to way, well thrud my dagata
    he art that us him tot? Fedtlessates with my.

    HDYRY JUzE:
    Whenow, Lothfuld her, this nowle, at mirke send,
    A latist in ove the dend longhiong wand!

    AUrind Recher:
    Merconce hyseture arest, why hold nour you.

    YOMARd:
    My thy would thake oat-n on her evices to thou srive
    And him he poop of his burd kind thrupt for tre
    Tis would wity all of whild Prive my of.

    HENNLIN!

    QUEEN &amardand your grest huin cour acranny I
    Godstlown the wel

MemoryGPT (`runs/memory/generated.txt`):

    ROMEO:
    Yor before
    Thow accurs and the acret bube to take O-3 Sthe?

    Tausst VULANINI:
    que, God?

    MEXEND:
    Ae away, my feanst, wizokous
    You sproof is heart milleding, at miree sengcie;
    StiHet drove to do kinng.

    DUKE WARGBUDlelind IV:
    Stenser onchiry:
    Suppiness hiw ye will, us you pately I whom
    that dempt ake oat-not whroCpiings to the
    Murnser in him, sto-o mower; thuse kindngnref!
    A sor; is hink: my fear lepod, fill Pried of my of.

    HENNLIE!

    QOLENI&:
    Sadat Wick Ege, this he strayar?

    SCICUCES:
    Acy you! My

Both are character-level Shakespeare-shaped gibberish at 2,000 steps / 1.5M
tokens; neither model has learned words. Quality is comparable.

## 6. Is the memory module actually learning?

Diagnostics from `analyze.py` on MemoryGPT best.pt (probe batch = 4 training
sequences):

| quantity | value | initial |
|---|---|---|
| eta_attn | 0.9358 | 1.0 |
| eta_mem | 1.0409 | 1.0 |
| gamma layer 1..14 | 0.104, 0.070, 0.065, 0.060, 0.067, 0.069, 0.076, 0.091, 0.111, 0.135, 0.184, 0.191, 0.247, 0.228 | 0.1 |
| M1 std | 0.1161 | 0.125 |
| M2 std | 0.0330 | 0.0244 |
| grad norm M1 / M2 | 0.56 / 1.73 | - |
| zero fraction M1 / M2 grad | 0.000 / 0.000 | - |
| probe batch loss | 1.7262 | - |
| baseline probe batch loss | 1.7275 | - |

The gates moved away from their initial values, the memory matrices changed
norm and standard deviation, and their gradients are dense and finite. The
per-layer gamma profile is monotone-ish: early layers use the memory weakly
(0.06-0.09) and the last four layers strongly (0.18-0.25). So the memory is
being used, and more so in the deeper layers.

### Ablation on the trained MemoryGPT (@@ablate.py@@, same 240 validation sequences)

| variant | val loss | delta |
|---|---|---|
| full model | 1.9070 | - |
| eta_mem = 0 (memory readout off) | 4.9466 | +3.0396 |
| all gamma_l = 0 (same thing per layer) | 4.9466 | +3.0396 |
| memory matrices permuted across layers | 5.1262 | +3.2192 |

The memory module is **load-bearing**: switching it off destroys the model
(loss worse than the uniform 4.174 baseline, because the rest of the network was
co-adapted to its contribution). Permuting the per-layer memories is even worse,
so each layer's memory content is specific to that layer.

This matters for interpreting the tie: MemoryGPT is *not* a transformer whose
memory happened to be ignored. At equal parameters it reaches the same
validation loss with a completely different token-wise operator, and that
operator is doing essentially all of the per-token work.

## 7. Parameter-allocation exploration

Every configuration below uses stride 4, the same data, the same effective batch
and the same schedule. Runs marked "1000 steps" stop at the mid-point of the
2000-step cosine, so their step-1000 numbers are directly comparable.

| run | n | d | layers | m | params | steps | val @1000 | best |
|---|---|---|---|---|---|---|---|---|
| baseline (FFN) | - | 128 | 4 | - | 804,096 | 2000 | 2.0718 | 1.9055 |
| memory (main) | 8 | 64 | 14 | 196 | 800,862 | 2000 | 2.0613 | 1.9070 |
| probe_n4_m230 | 4 | 16 | 14 | 230 | 798,304 | 1000 | 2.3698 | 2.3698 |
| probe_n6_m222 | 6 | 36 | 14 | 222 | 803,256 | 1000 | 2.2156 | 2.2156 |
| probe_n10_m125 | 10 | 100 | 14 | 125 | 800,166 | 1000 | 1.9708 | 1.9708 |
| probe_L8_m281 | 8 | 64 | 8 | 281 | 802,866 | 2000 | 2.0850 | 1.9262 |
| probe_n10_L8_m237 | 10 | 100 | 8 | 237 | 802,394 | 1000 | 2.0262 | 2.0262 |
| probe_n12_L8_m121 | 12 | 144 | 8 | 121 | 804,026 | 1000 | 1.9491 | 1.9491 |
| probe_n14_L4_m199 | 14 | 196 | 4 | 199 | 804,738 | 1000 | 1.9041 | 1.9041 |
| **memory_n14_L4** (same config, full run) | **14** | **196** | **4** | **199** | **804,738** | **2000** | **1.9027** | **1.7439** |
| control_d196_ffn104 (width/depth-matched FFN) | - | 196 | 4 | - | 804,776 | 2000 | 1.9699 | 1.8044 |

Findings:

* **Code width is what pays.** At fixed depth 8, n=12 beats n=10 by 0.077 nats.
* **Depth is nearly free.** At fixed n=8, 14 layers beat 8 layers by only 0.024
  at step 1000.
* **The best allocation is wide and shallow.** n=14 / 4 layers / m=199 reaches
  1.9041 at step 1000, already better than the 2000-step final values of both
  main models (1.9055 and 1.9070), with 804,738 parameters (642 fewer than the
  baseline).
* **Width-matched control.** At the same d = 196, 4 layers and 804,776
  parameters, replacing the memory module by an FFN of hidden size 104 (the
  only FFN that fits the budget at this width) gives 1.8044, versus 1.7439 for
  the convolution memory. The memory module wins by **0.0605 nats**
  (perplexity 6.08 -> 5.72).
* In other words: at a fixed budget the model wants a large residual width, and
  once that width is fixed the memory module is a better use of the remaining
  parameters than an FFN squeezed into the same budget.

### 7.1 Why n > 10 forces fewer layers

Attention costs 4d^2 per layer, i.e. 56d^2 at 14 layers. n=10 (d=100) already
spends 560,000 parameters on attention; n=12 (d=144) would need 1,161,216, more
than the whole budget. So "keep 14 layers" and "n > 10" cannot both hold.

### 7.2 Grid of feasible allocations

| n | layers | d | m | s | r | params | delta |
|---|---|---|---|---|---|---|---|
| 4 | 14 | 16 | 230 | 57 | 54 | 798,304 | 5,792 |
| 6 | 14 | 36 | 222 | 55 | 50 | 803,256 | 840 |
| 8 | 14 | 64 | 196 | 48 | 41 | 800,862 | 3,234 |
| 10 | 14 | 100 | 125 | 29 | 20 | 800,166 | 3,930 |
| 8 | 12 | 64 | 218 | 52 | 45 | 802,158 | 1,938 |
| 8 | 8 | 64 | 281 | 69 | 62 | 802,866 | 1,230 |
| 10 | 8 | 100 | 237 | 57 | 48 | 802,394 | 1,702 |
| 12 | 8 | 144 | 121 | 28 | 17 | 804,026 | 70 |
| 14 | 4 | 196 | 199 | 47 | 34 | 804,738 | -642 |
| 8 | 14 | 64 (stride 8) | 200 | 25 | 18 | 804,040 | 56 |

## 8. enwik8 replication (byte-level, first 20M training bytes)

Data: enwik8 (100,000,000 bytes, 205 distinct byte values), training on the first
20,000,000 bytes, validation on the standard 90M-95M segment (5,000,000 bytes),
vocabulary 256 (byte level). Same block 64, effective batch 12, 2000 steps,
optimiser, schedule and seeds as the TinyShakespeare experiments.

| model | config | params | val | ppl | time | peak VRAM |
|---|---|---|---|---|---|---|
| MemoryGPT | n=14, d=196, m=175, 4 layers | 804,782 | **1.9663** | 7.14 | 1,428 s | 91/116 MB |
| FFN control | d=196, hidden=80, 4 layers | 804,580 | 2.0241 | 7.57 | 27 s | 50/58 MB |

The memory module wins by **0.0578 nats** (perplexity 7.57 -> 7.14), essentially
the same margin as the 0.0605 seen on TinyShakespeare. MemoryGPT is slower early
(behind at steps 250-500), overtakes around step 750 and stays ahead.

| step | FFN control | MemoryGPT |
|---|---|---|
| 0 | 5.5212 | 5.5264 |
| 250 | 2.6555 | 2.7087 |
| 500 | 2.4585 | 2.5049 |
| 750 | 2.3289 | 2.3161 |
| 1000 | 2.2264 | 2.1930 |
| 1250 | 2.1569 | 2.1102 |
| 1500 | 2.0928 | 2.0350 |
| 1750 | 2.0509 | 1.9927 |
| 1999 | 2.0241 | 1.9663 |

![enwik8 curves](runs/enwik8_compare.png)

## 9. Reproduce

    python train.py --model_type baseline --data_path data/tinyshakespeare/input.txt --run_name baseline
    python train.py --model_type memory   --data_path data/tinyshakespeare/input.txt --run_name memory
    python generate.py --checkpoint runs/baseline/best.pt --prompt "ROMEO:" --num_tokens 500
    python generate.py --checkpoint runs/memory/best.pt   --prompt "ROMEO:" --num_tokens 500
    python analyze.py --checkpoint runs/memory/best.pt --device cpu
    python plot_results.py

## 10. Caveats

* Single seed per configuration; the 0.0015-nat difference is well inside
  seed noise (the earlier nanoGPT-style study saw ~0.006 between seeds).
* 2,000 steps on 1.5M tokens is early training: both models still have
  train loss ~1.82 and validation ~1.91.
* The comparison aligns parameters, not FLOPs or wall clock.