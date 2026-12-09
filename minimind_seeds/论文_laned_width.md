# Laned Width: Block-Diagonal Width Factorization for Language Models

**Anonymous / Independent Researcher**

---

## Abstract

Widening a transformer (increasing $d$) is the most direct way to add capacity, but its cost is quadratic: every attention projection and the MLP scales as $d^2$. We study a different way to buy width. A token's representation is expanded to $S\cdot d$ and split into $S$ lanes; each lane carries its own Q/K/V/output projections, its own causal attention history, and the lanes exchange information only inside a single token, through an attention over $S$ elements. The MLP is shared across lanes, so its parameters do not grow with $S$. The only structural difference from a dense model of width $S\cdot d$ is that the projections are block-diagonal and the MLP is weight-tied across lanes.

At 26M-parameter scale, on 862M training tokens, with three seeds and paired comparison, the $S{=}2$ laned model (44.9M parameters, 7.65M MAC per layer) lowers validation loss by **0.0371 ± 0.0082** relative to a standard 512-wide baseline (25.8M, 6.4M MAC), with all three seeds agreeing in sign. A dense 1024-wide model (96.7M, 11.97M MAC) reaches 0.155 below the baseline, i.e. the laned model recovers roughly a quarter of dense widening's benefit at under half the parameters and 64% of the per-layer compute. We also report that the design is *not* free: fragmented operators make it 27% slower in wall-clock than the dense model despite lower FLOPs, and the per-lane output projections contradict the "aggregation points must stay full-rank" argument recently made for block-diagonal projections.

---

## 1. Introduction

Increasing width is expensive in a specific way: the cost is quadratic in $d$, while the information a token carries grows linearly. For a fixed parameter or FLOP budget, a natural question is whether one can obtain a wider *nominal* token representation without paying the quadratic price.

We study a simple factorization. Let the token representation have width $S\cdot d$ and be partitioned into $S$ contiguous lanes of width $d$. Each lane is processed by a block that is architecturally identical to the baseline block, so every matrix multiply still operates on $d$ (not $S\cdot d$) dimensions. Lanes do not share attention history; they interact only through a length-$S$ attention computed *within* each token. The MLP weights are shared across lanes.

This differs from dense widening in exactly two ways: (i) attention and MLP projections become block-diagonal instead of dense, and (ii) the MLP is weight-tied across lanes. It differs from compression-oriented block-diagonal work (Section 2) in intent: there, block-diagonality is used to make a fixed-width model cheaper; here, it is used to make a wider model cost like a narrow one.

Contributions:

1. A laned-width decoder with per-lane projections, per-lane causal attention, a length-$S$ intra-token attention, and a shared MLP (Section 3).
2. A controlled comparison at 26M scale, three seeds, identical data order, including both a narrow baseline and a dense model of the same nominal width (Section 5).
3. An honest accounting of the engineering cost (wall-clock, memory) and of a structural tension with recent block-diagonal findings (Section 6).

---

## 2. Related Work

**Block-diagonal and structured linear layers.** Replacing dense matrices with block-diagonal or butterfly factors is an old idea, from grouped convolutions in ResNeXt and ShuffleNet to structured transforms in transformers. Monarch Mixer combines block-diagonal factors with a *fixed permutation* to recover cross-block mixing, and argues explicitly that block-diagonality alone is insufficient; SCHEME applies block-diagonal MLPs to ViTs and adds a parameter-free channel-covariance attention to mix groups; HDPL (arXiv:2602.07070) replaces Q/K/V/Gate/Up of a Llama-style model with a block-diagonal plus low-rank-VAE operator and reports a 6.8% parameter reduction with a 0.0368 nat lower validation loss on a 4-layer, 512-wide model, at the cost of ~44% throughput. All of these use block-diagonality as **compression**. HDPL additionally argues that the output and down projections must remain dense so that the residual aggregation points retain full rank — a claim our architecture deliberately violates (Section 6.2).

**Multi-stream and width partitioning.** Multi-Stream Transformers run several parallel streams that merge only at the end; Hyper-Connections widen the residual stream into $n$ streams with learned routing; Crossformer alternates cross-time attention (per variate) with cross-dimension attention (within a time step) and shares the FFN across variates — structurally the closest published skeleton to ours, though in multivariate forecasting and without a width-scaling motivation. SliceMoE (EMNLP 2025) partitions a token's $d$-dimensional hidden vector into $S$ contiguous slices and routes each slice to top-$k$ experts, i.e. it slices width but sends slices to *different* parameters. In contrast, all lanes here are processed by the *same* MLP.

**Intra-token / channel attention.** Mixing across channels within a position appears in MLP-Mixer (channel-mixing), DaViT (channel group attention) and Restormer (transposed attention). DaViT's channel tokens aggregate over all spatial positions; our intra-token attention is strictly per-position with sequence length $S$.

**Parameter sharing.** Cross-layer sharing (ALBERT, Universal Transformer) and shared experts in MoE (DeepSeekMoE) tie parameters across depth or across experts. Weight-tying an MLP across *width partitions* of one token, while keeping per-partition attention unshared, is — to our knowledge — not covered by these lines.

**Relation to MoE.** Our design is *not* conditional computation: there is no router, no top-$k$, and every token uses every parameter. What is "sparse" is the weight matrix (a zero off-diagonal block), not the activation.

---

## 3. Method

### 3.1 Architecture

Let $S$ be the number of lanes, $d$ the per-lane width. A token id is embedded into $\mathbb{R}^{S\cdot d}$ and reshaped to $(S, d)$.

Each block has three pre-LN residual sublayers, with no gates:

1. **Intra-token attention.** The $S$ lane vectors of the same token attend to each other (sequence length $S$, no causal mask). Each lane has its own $W_q, W_k, W_v$ and output projection; the attention is standard scaled dot-product attention.
2. **Context attention.** Each lane performs causal self-attention over its own history only (RoPE, grouped-query attention), again with per-lane projections.
3. **MLP.** One SwiGLU MLP ($d \to 4d \to d$), **shared across lanes**, applied to each lane independently.

![Architecture](fig_sparse_arch.png)

At the output, the $S$ lanes are concatenated to $S\cdot d$, normalized with RMSNorm over the full $S\cdot d$ vector, and projected onto the vocabulary through the tied embedding matrix; logits are multiplied by $1/S$.

### 3.2 Parameters and compute

For $d=512$, $S=2$, 8 layers, vocabulary 6400:

| Model | Parameters | MAC per layer |
|---|---|---|
| Narrow baseline ($d{=}512$) | 25.8M | 6.4M |
| **Laned ($S{=}2$, $d{=}512$)** | **44.9M** | **7.65M** |
| Dense ($d{=}1024$) | 96.7M | 11.97M |

The laned model reads 1024-wide tokens at 1.20× the baseline's per-layer compute and 1.74× its parameters, whereas true dense widening to 1024 costs 1.87× compute and 3.74× parameters. The saving comes entirely from (i) block-diagonal projections and (ii) the shared MLP (one MLP instead of two).

### 3.3 Initialization

With tied embeddings and RMSNorm before the logits, the self-token logit at initialization scales as $d_{\text{eff}}\cdot\sigma$ where $\sigma$ is the embedding standard deviation. For $d_{\text{eff}}=1024$ this gives an initial cross-entropy near 20 instead of the $\ln V \approx 8.76$ of a uniform predictor. We therefore initialize embeddings with $\sigma = 0.02\cdot(512/d)$ for both the laned and dense models, which puts the initial loss near 10 for every arm and removes an otherwise large discrepancy in early optimization.

---

## 4. Experimental setup

| Item | Value |
|---|---|
| Data | docs_mini, 1,268,238 documents × 2 epochs |
| Sequence length | 340 (BOS + text + EOS + padding) |
| Effective batch | 256 documents = 87,040 slot tokens per step |
| Steps | 9,908 (≈862M slot tokens) |
| Optimizer | AdamW, lr 5e-4, cosine 1.0→0.1, no warmup, grad-clip 1.0 |
| Precision | bf16 |
| Validation | fixed 2000 documents, 426,825 non-padding tokens |
| Seeds | 101 / 202 / 303, identical data order across arms |
| Hardware | single RTX 4090 (24 GB) |

All arms share the same data partition and the same per-step document order, derived from a deterministic seed sequence, so comparisons are paired.

---

## 5. Results

![Validation loss](fig_seed_compare.png)

**Final validation loss (step 9,908):**

| Model | seed 101 | seed 202 | seed 303 | mean ± std |
|---|---|---|---|---|
| Narrow (512) | 2.0432 | 2.0444 | 2.0370 | **2.0415 ± 0.0033** |
| **Laned (2×512)** | 2.0005 | 2.0012 | 2.0116 | **2.0044 ± 0.0051** |
| Dense (1024) | 1.8862 | — | — | 1.8862 |

**Paired differences (laned − narrow):**

| seed | difference |
|---|---|
| 101 | −0.0427 |
| 202 | −0.0432 |
| 303 | −0.0254 |
| **mean** | **−0.0371 ± 0.0082** |

All three seeds agree in sign; the mean difference is about 11× the baseline's seed-to-seed standard deviation. Perplexity falls from 7.70 to 7.42; top-1 accuracy rises from 55.48% to 55.98%.

**Trajectory (seed 101).** The gap is negative at every one of the nine evaluation points and grows monotonically: −0.003 (100M), −0.017, −0.029, −0.032, −0.038, −0.038, −0.041, −0.042, −0.043 (862M tokens).

---

## 6. Discussion

### 6.1 Where the gain comes from, and what it costs

Relative to the narrow baseline, the laned model spends 1.74× parameters and 1.20× FLOPs to gain 0.037 nats. The dense model spends 3.74× and 1.87× to gain 0.155. In other words, laned width recovers roughly a quarter of dense widening's benefit for under half the parameters of the dense model.

The trade-off reverses on wall-clock: the laned model takes 0.99 s/step against 0.78 s/step for the *denser and larger* model, and 8.53 GB versus 4.57 GB of memory. Because each lane multiplies 512-wide matrices instead of one 1024-wide matrix, and because there are three sublayers instead of two, GPU efficiency drops. The laned model is cheaper in parameters and FLOPs, more expensive in time and memory.

### 6.2 A tension with the "aggregation points must be full-rank" argument

HDPL argues that output and down projections must remain dense because they are the points where branch signals are summed back into the residual stream, and a block-diagonal operator there would destroy full-rank mixing. Our architecture does the opposite: each lane has its own output projection, i.e. the attention write-back is block-diagonal.

A plausible reconciliation is that the mixing does not have to happen *at* the write-back, only *before the next read*. In our block, the very first sublayer of every layer is a cross-lane attention, so lane signals are re-mixed before any lane-specific computation consumes them. Whether this is sufficient, or whether a dense output projection would further help, is an open empirical question that we flag rather than answer.

### 6.3 Why two lanes rather than four

An earlier version with $S=4$ — but also with an incorrect structure (a learned scalar gate on the cross-lane branch, and cross-lane attention applied after rather than before context attention) — underperformed the 512 baseline at several checkpoints. The corrected structure presented here was validated at $S=2$ only. We therefore cannot separate the effect of $S$ from the effect of the structural fix, and make no claim about the optimal number of lanes.

---

## 7. Limitations

1. **Single scale.** All results are at 26M parameters on a 6,400-token vocabulary. Whether the benefit persists, grows, or vanishes at larger scale is untested.
2. **Not parameter-matched.** The laned model has 1.74× the baseline's parameters and the dense model 3.74×; the comparison is between *design points on a cost-quality curve*, not an equal-cost comparison.
3. **No ablation isolating the intra-token attention.** A single-stream model with block-diagonal QKV and no cross-lane attention would separate the contribution of the mixing step from that of the factorization. We did not run it.
4. **No $S$ sweep** (only $S=2$ with the corrected structure).
5. **Single dataset, single task.** Language-modeling loss and top-k accuracy only; no downstream evaluation.
6. **Dense reference is single-seed.**

---

## 8. Conclusion

Splitting a token's width into lanes that share an MLP but not their attention projections yields a model that is nominally as wide as a dense model of twice the width, at under half its parameters and 64% of its per-layer FLOPs. At 26M scale it improves validation loss by 0.037 ± 0.008 over a narrow baseline, consistently across three seeds, and recovers about a quarter of what dense widening buys. It is slower and more memory-hungry than the dense model in wall-clock terms, and it violates a recently argued constraint on where block-diagonal operators may be placed; both issues are, in our view, the most interesting things to resolve next.

---

## References

1. Khasia, V. *Hybrid Dual-Path Linear Transformations for Efficient Transformer Architectures.* arXiv:2602.07070, 2026.
2. Vejendla, H. *SliceMoE: Routing Embedding Slices Instead of Tokens for Fine-Grained and Balanced Transformer Scaling.* EMNLP 2025. https://aclanthology.org/2025.emnlp-main.807/
3. Fu et al. *Monarch Mixer: A Simple Sub-Quadratic GEMM-Based Architecture.* NeurIPS 2023. arXiv:2310.12109.
4. *SCHEME: Scalable Channel Mixer for Vision Transformers.* arXiv:2312.00412.
5. Zhang & Yan. *Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting.* ICLR 2023. https://openreview.net/forum?id=vSVLM2j9eie
6. *Multi-Stream Transformers.* arXiv:2107.10342.
7. Ding et al. *DaViT: Dual Attention Vision Transformers.* ECCV 2022. arXiv:2204.03645.
8. Lan et al. *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations.* arXiv:1909.11942.
9. Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* ACL 2024. arXiv:2401.06066.
10. Nie et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* arXiv:2211.14730.
11. Tolstikhin et al. *MLP-Mixer: An all-MLP Architecture for Vision.* arXiv:2105.01601.
12. Zhu et al. *Restormer: Efficient Transformer for High-Resolution Image Restoration.* arXiv:2111.09881.
13. *Hyper-Connections.* arXiv:2409.19606.
14. Dehghani et al. *Universal Transformers.* arXiv:1807.03819.
