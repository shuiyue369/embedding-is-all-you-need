# Convolutional Memory Activation-Code LM

Minimal 1-block implementation, no M2. TinyShakespeare char-level, 90/10 split, vocab 65.
RTX 4090 24GB, CUDA 13.2, PyTorch 2.13.0+cu132, bf16 autocast.

## 1. Main results

| Config | Seeds | Val loss | Params | Notes |
|---|---:|---:|---:|---|
| **A0 baseline** | 3 | **1.7397 ± 0.0213** | 1,602,273 | full LCN, s1=8 |
| A2 no LCN | 3 | 1.7539 ± 0.0284 | 1,602,273 | close to A0 |
| **A7 subtract_only** | 3 | **1.7581 ± 0.0276** | 1,602,273 | close to A0 |
| A3 additive bottleneck | 3 | 1.7927 ± 0.0136 | 1,416,657 | 11.6% fewer params |
| A6b FFN-2432 | 3 | 1.7963 ± 0.0048 | 1,541,120 | near-param FFN control |
| A4 frozen random M1 | 3 | 1.8093 ± 0.0215 | 1,602,273 | random memory still works |
| A6 FFN-1024 | 3 | 1.8167 ± 0.0034 | 820,224 | smaller FFN control |
| A1 non-overlap s1=16 | 3 | 1.8722 ± 0.0248 | 1,605,345 | f=16 |
| A5 gate=0 | 3 | 2.0867 ± 0.0050 | 1,602,273 | no memory branch |
| B1 gelu before LCN | 1 | 1.7305 | 1,602,273 | single seed |
| B2 M1 lr x3 | 1 | 1.7217 | 1,602,273 | single seed |
| B5b overlap, f=16, C=56 | 1 | 1.8727 | 1,593,865 | single seed |

Full per-seed values:

- A0: 1.7347, 1.7630, 1.7213
- A7: 1.7436, 1.7899, 1.7408
- A3: 1.8068, 1.7918, 1.7796
- A6b: 1.8015, 1.7920, 1.7956
- A4: 1.8216, 1.8218, 1.7844
- A1: 1.8435, 1.8856, 1.8874

A0 is best, but A2 and A7 are within one seed std. Full LCN is not clearly justified by val loss.
A0 beats frozen-random-M1 A4 by 0.070, and gate=0 A5 by 0.347. The learned memory adds a modest amount,
but the branch itself carries much more value than the learned M1 alone.

## 2. Diagnostics at step 2000 (seed 1337 or mean where noted)

| Config | max_cos | selectivity | grad_PR | rel_update |
|---|---:|---:|---:|---:|
| A0 | 0.3444 ± 0.0023 | 53.19 ± 4.67 | 74.77 ± 3.77 | 5.86e-4 |
| A2 | 0.3522 ± 0.0038 | 31.20 ± 3.23 | 79.41 ± 1.38 | 5.86e-4 |
| A7 | 0.3506 ± 0.0035 | 52.74 ± 4.88 | 73.30 ± 1.92 | 5.86e-4 |
| A3 | 0.3616 ± 0.0057 | 56.59 ± 3.73 | 68.67 ± 4.62 | 5.86e-4 |
| A4 | 0.2460 ± 0.0007 | 29.60 ± 2.90 | N/A | 0 |
| A1 | 0.4755 ± 0.0054 | 35.50 ± 3.65 | 11.39 ± 1.39 | 5.86e-4 |
| A5 | 0.2446 ± 0.0025 | 29.44 ± 2.05 | 0 | 0 |
| B1 | 0.3524 | 16.43 | 73.29 | 5.82e-4 |
| B2 | 0.4000 | 116.54 | 76.82 | 8.66e-4 |
| B5b | 0.3533 | 28.13 | 63.43 | 5.94e-4 |

A6/A6b have no memory branch, so these are N/A.
A5's D6/D7 are 0 by construction.

## 3. D6 topology permutation and D7 gate ablation

| Config | D6 delta | D7 delta |
|---|---:|---:|
| A0 | 1.6845 ± 0.0432 | 0.8801 ± 0.0707 |
| A7 | 1.6237 ± 0.0489 | 0.8413 ± 0.1140 |
| A2 | 1.5616 ± 0.1157 | 0.8845 ± 0.1003 |
| A3 | 1.4919 ± 0.0629 | 0.8088 ± 0.0217 |
| A4 | 1.1939 ± 0.1088 | 0.6092 ± 0.0429 |
| A1 | 0.9765 ± 0.1343 | 0.5509 ± 0.0776 |
| A5 | 0 | 0 |
| B1 | 2.0796 | 0.8363 |
| B2 | 1.8596 | 1.0869 |
| B5b | 1.0305 | 0.6323 |
| A6/A6b | N/A | N/A |

The D6 effect is large, but A4 also has a large D6 effect. D6 therefore proves sensitivity to the spatial
arrangement of M1, not that the learned memory specifically benefits from overlap.

## 4. Phase A checkpoint probes

### T1 tau probe

tau_scale in 0.25..4 changes val by less than 1e-4 for A0/A1/A4.
theta gradient mean is 4.4e-9 (A0), 2.8e-9 (A1), 1.5e-8 (A4), versus w_out 7.6e-4, 4.0e-4, 6.1e-4.
The 0.3-0.5% logits change is LCN epsilon/numerical drift.

Verdict: tau is functionally dead. B1 is justified, but B1 failed to produce useful tau differentiation.

### T2 spatial interventions

Delta val versus normal:

| Config | dT2a code perm | dT2b response perm | dT2c spatial mean | dT2c LCN off |
|---|---:|---:|---:|---:|
| A0 | +1.616 | +1.669 | +1.744 | +1.797 |
| A1 | +1.126 | +1.016 | +0.798 | +1.121 |
| A4 | +1.167 | +1.095 | +1.035 | +1.229 |

Spatial arrangement is used. However, every intervention is catastrophic, including A4; these probes
do not isolate overlap value. The LCN-off T2c control excludes the constant-map normalization confound.

### T3 variance decomposition

| Config | tsf | pair_cos | tsf min | channels below 0.1 |
|---|---:|---:|---:|---:|
| A0 | 0.9247 | -0.0008 | 0.9160 | 0 |
| A1 | 0.9104 | -0.0005 | 0.8961 | 0 |
| A2 | 0.9358 | -0.0009 | 0.9320 | 0 |

Token-specific variance dominates; the public-template hypothesis is rejected.

### T4 M1 weight diversity

| Config | PR_weight | common energy | norm ratio |
|---|---:|---:|---:|
| A0 | 166.69 | 0.0000 | 1.312 |
| A1 | 88.31 | 0.0000 | 1.309 |
| A4 | 204.33 | 0.0000 | 1.000 |

Weights are diverse; no norm explosion.

### T5 gate scale

A0: x0.5=1.7834, x1=1.7347, x2=1.7820, x4=1.8450.
A1 and A4 also prefer x1. Gate amplitude is already well tuned.

## 5. Phase B single-seed results

| Variant | Val | Delta vs control | Tau std | M1 norm ratio |
|---|---:|---:|---:|---:|
| B1 gelu before LCN | 1.7305 | -0.0042 vs A0 | 0.020 | 1.32 |
| B2 M1 lr x3 | 1.7217 | -0.0130 vs A0 | 0.0014 | **2.67** |
| B5b overlap f=16 C=56 | 1.8727 | +0.0292 vs A1 | 0.001 | 1.29 |

Decision gate:
- B1 tau std 0.02 is far below 0.5. The GELU helps val by only 0.004 and does not fix tau; B1 fails the intended mechanism.
- B2 is the best single-seed val, but +0.013 is inside A0's seed std (0.021), and M1 norm is already 2.67x. Not a strong signal.
- B5b is worse than A1 by 0.029. Under the clean same-f, same-backbone control, overlap does not help.
  The A1 disadvantage is not rescued by overlap; withdraw the claim that overlap is a demonstrated core mechanism.
- Stop B4/B6/B7. Do not spend multi-seed runs.

## 6. Overall judgment

1. Learned memory helps: A0 1.7397 vs A4 1.8093 (-0.070) and A5 2.0867.
2. The gain is modest; the branch without a learned M1 still gets 1.81. The architecture is not yet a clear win over an FFN control:
   A6b 1.7963 vs A0 1.7397, A0 better by 0.057 at similar parameter count.
3. Full LCN is not clearly needed: A2 (none) 1.7539, A7 (subtract only) 1.7581, both within noise of A0.
4. Overlap is not supported by the clean B5b control. D6 shows spatial sensitivity, but not a specific overlap advantage.
5. tau is dead; B1 did not revive it. The next architectural change should not be more tau tuning.
6. A3 is efficient: 1.7927 with 1.417M params (11.6% fewer), only 0.053 behind A0. Worth keeping as an efficiency baseline.
7. Diagnostics: high tsf, high weight PR, no norm explosion, gate already optimal. The bottleneck is not collapse or DC channels.

## 7. Reproduction

    source /root/ai-env.sh
    cd /root/conv_memory_lab
    python -m unittest discover -s tests -v
    python train.py --config A0 --seed 1337
    bash run_ablations.sh all
    python phase_a.py
    bash run_ablations.sh phaseB
    python summarize.py runs

## 8. Checkpoints

30 checkpoints exist under runs/<config>_seed<seed>/checkpoint.pt (27 A runs + 3 B runs), about 6.2 MB each.
Each contains model state_dict, config, config_name and val_loss. Optimizer/RNG state is not saved.
Forward-only recomputation of D2b/D6c is possible; exact resume training is not.
