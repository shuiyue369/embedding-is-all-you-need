# PHASE A: checkpoint-only probes

All evaluations use the fixed eval RNG (seed 9999, 64 val batches). No training, no queue changes.

## T1: tau_scale probe

| Config | s | rel logits | val |
|---|---:|---:|---:|
| A0 | 0.25 | 4.203e-03 | 1.7347 |
| A0 | 0.5 | 4.001e-03 | 1.7347 |
| A0 | 1.0 | 0.000e+00 | 1.7347 |
| A0 | 2.0 | 3.821e-03 | 1.7347 |
| A0 | 4.0 | 3.799e-03 | 1.7347 |
| A1 | 0.25 | 3.790e-03 | 1.8435 |
| A1 | 0.5 | 3.581e-03 | 1.8435 |
| A1 | 1.0 | 0.000e+00 | 1.8435 |
| A1 | 2.0 | 2.799e-03 | 1.8435 |
| A1 | 4.0 | 2.937e-03 | 1.8436 |
| A4 | 0.25 | 4.867e-03 | 1.8216 |
| A4 | 0.5 | 4.562e-03 | 1.8216 |
| A4 | 1.0 | 0.000e+00 | 1.8216 |
| A4 | 2.0 | 4.374e-03 | 1.8217 |
| A4 | 4.0 | 4.382e-03 | 1.8216 |

Gradient mean |g|:

| Config | theta | gate | M1 | w_out | stem | attn |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 4.379e-09 | 7.178e-02 | 8.267e-04 | 7.555e-04 | 5.409e-02 | 9.457e-04 |
| A1 | 2.790e-09 | 2.124e-02 | 5.270e-04 | 4.030e-04 | 5.351e-02 | 1.220e-03 |
| A4 | 1.524e-08 | 1.895e-01 | N/A | 6.102e-04 | 8.259e-02 | 1.206e-03 |

## T2: spatial interventions

| Config | normal | T2a a_perm | T2b r_perm | T2c r_mean | T2c with LCN off |
|---|---:|---:|---:|---:|---:|
| A0 | 1.7347 | 3.3506 | 3.4034 | 3.4782 | 3.5311 |
| A1 | 1.8435 | 2.9696 | 2.8593 | 2.6418 | 2.9644 |
| A4 | 1.8216 | 2.9883 | 2.9169 | 2.8566 | 3.0506 |

Deltas versus normal:

| Config | dT2a | dT2b | dT2c | dT2c_lcn_none |
|---|---:|---:|---:|---:|
| A0 | +1.6159 | +1.6688 | +1.7435 | +1.7965 |
| A1 | +1.1261 | +1.0157 | +0.7982 | +1.1209 |
| A4 | +1.1667 | +1.0953 | +1.0349 | +1.2290 |

T2c caveat: with LCN full, a spatially constant map has zero variance and is normalized to zero, so T2c removes not only space but also the whole response. T2c with LCN off is the cleaner spatial-only control.

## T3: token-specific variance

| Config | tsf | pair_cos | tsf min | tsf max | channels <0.1 |
|---|---:|---:|---:|---:|---:|
| A0 | 0.9247 | -0.0008 | 0.9160 | 0.9315 | 0 |
| A1 | 0.9104 | -0.0005 | 0.8961 | 0.9218 | 0 |
| A2 | 0.9358 | -0.0009 | 0.9320 | 0.9426 | 0 |

## T4: M1 weight diversity and norm

| Config | PR_weight | common_energy | M1 norm start | end | ratio |
|---|---:|---:|---:|---:|---:|
| A0 | 166.69 | 0.0000 | 20.4725 | 26.8582 | 1.3119 |
| A1 | 88.31 | 0.0000 | 20.4725 | 26.7993 | 1.3090 |
| A4 | 204.33 | 0.0000 | 20.4725 | 20.4725 | 1.0000 |

## T5: gate scale

| Config | x0.5 | x1 | x2 | x4 |
|---|---:|---:|---:|---:|
| A0 | 1.7834 | 1.7347 | 1.7820 | 1.8450 |
| A1 | 1.9146 | 1.8435 | 1.9448 | 2.1491 |
| A4 | 1.8794 | 1.8216 | 1.9232 | 2.1164 |

## Verdict

- T1: theta grad mean is 4.4e-9 (A0), 2.8e-9 (A1), 1.5e-8 (A4), versus w_out 7.6e-4 / 4.0e-4 / 6.1e-4. Per-config val change across tau_scale 0.25..4 is below 1e-4. The 0.3-0.5% logits change is LCN epsilon/numerical drift, not functional temperature. tau is effectively dead; B1 is justified.
- T2: every intervention is catastrophic. T2c with LCN off is +1.80 (A0), +1.12 (A1), +1.23 (A4). Spatial arrangement is used, but all interventions also break the learned readout, so T2 does not isolate the value of overlap; B5b is still required.
- T3: tsf is 0.925 (A0), 0.910 (A1), 0.936 (A2); pair_cos is about 0; no channel is below 0.1. The public-template hypothesis is rejected.
- T4: PR_weight is 166.7 (A0), 88.3 (A1), 204.3 (A4); common energy is 0.0; M1 norm ratio is 1.31 / 1.31 / 1.00. No norm explosion; weights are diverse.
- T5: A0 is best at gate x1 (1.7347); x0.5=1.7834, x2=1.7820, x4=1.8450. The gate amplitude is already well tuned.
- Decision: run B1, B2, B5b. B4/B6/B7 remain conditional.
