# Experiment log — MemoryGPT 50M

## 2026-11-18 01:30  Phase 0: numerics check + DC hypothesis test

Context: after 300M tokens at lr 1e-3 the loss plateaued (val 4.588); lowering lr to
2e-4 for 50M tokens gave val 4.42 immediately. A literature review (subagent report,
`research/memory_module_training_report.md`) predicted the observed branch magnitude
||R||/||u|| = 162 from fan-in gain 0.58*sqrt(784*81) ~= 146, i.e. the branch is doing
what an unnormalized double sum must do.

Changes recorded in this step (diagnostics only, no model change):
1. check torch.backends.cudnn.allow_tf32 / matmul.allow_tf32 / *_reduced_precision_reduction
2. FP32 channel sum reference vs the current (bf16) path
3. DC test: recompute the 6-channel cancellation ratio after
   (a) subtracting each channel's spatial mean of H,
   (b) subtracting the token-mean of H (per channel, per pixel).
   If the ratio returns to ~0.4 the cancellation is a DC/scale artefact;
   if it stays ~0.013 the channels are genuinely anti-correlated.

Planned next (not yet implemented):
- kernel normalisation in both scans: K <- K - mean(K); K <- K/||K||_2; then F <- F/sqrt(fan_in)
- optional parameter-free RMSNorm on the 784-d memory output (--rnorm, already implemented,
  default off, verified to add 0 params)
- per-tensor LR groups (M1/M2 up, gates down) + unit-wise adaptive clipping
