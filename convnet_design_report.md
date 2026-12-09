# Designing a Per-Token-Kernel "Memory Module": What Modern ConvNets Actually Teach Us

**Prepared for:** the 50M-param LM whose FFN is replaced by a two-scan, image-as-kernel module.
**Prepared by:** convnet-research (subagent), 2026-11-18.
**Method:** primary sources fetched and read during this session (arXiv HTML/abs, CVF open access). Every number below is quoted from the paper text unless explicitly marked **[unverified]**. Section 9 turns the evidence into ranked, costed changes; Section 10 is the short list.

---

## 0. TL;DR

1. **Your 162x is a missing normalization, not a hyperparameter problem.** Every modern large-kernel ConvNet puts a norm immediately after the spatial op (ConvNeXt: 7x7 DW then LayerNorm; RepLKNet: conv then BN; InternImage: DCNv3 then LN). You have *two* un-normalized correlations in series, each of which multiplies standard deviation by roughly sqrt(taps): sqrt(784) = 28, then sqrt(5329) = 73, product 2044. Shrinking gamma to 0.027 treats the symptom and also attenuates the gradient into M1/M2 by the same factor.
2. **Rank-1 channels are the *optimal* solution of your readout, not a bug in the images.** The write is R = (1/sqrt(6)) * sum_c Y_c and the output is a single 784-d map. Any linear channel mixing followed by a sum collapses to 6 scalars, so the loss contains no term that rewards channel diversity; identical gradients then make the 6 branches converge to the same function. GRN cannot fix a *post-hoc* collapse (if all channel norms are equal, its gate is ~1 for every channel). You need a *token-dependent* readout (gating) or *structural* asymmetry (different dilation/scale per channel) to make diversity profitable.
3. **The gradients into M1/M2 are probably not "starved".** 4.79M image params out of ~50M is 9.6% of parameters; 5.3% + 3.9% = 9.2% of squared gradient norm is *almost exactly proportional*. The pathology is the rank/conditioning of that update (a near-constant token code A makes every update nearly rank-1), not its magnitude.
4. **The design rule that matters most for you:** never aggregate branches without a learned, input-dependent gate. ResNeXt sums, but only after each branch has its own 1x1 projection (equivalently: concat + 1x1); Inception concatenates + 1x1; SKNet uses softmax attention over branches; ConvNeXt V2's GRN beat SE and CBAM at 20M fewer params (84.6 @ 89M vs 84.4/84.5 @ 109M).
5. **A static 3x3 conv in parallel with each scan is the cheapest optimisation fix in the literature.** RepLKNet's structural re-parameterization (13x13 + 3x3) turns 72.53 into 73.24 and makes 9->13 non-degrading; without an identity shortcut, 13x13 collapses MobileNetV2 from 68.67 to 53.98. Your module has no such "easy path" for gradients.

---

## 1. Block-design lineage: what each step actually solved

| Model (year) | Block | Spatial op | Channel op | Norm / act | Params / FLOPs / IN-1k top-1 |
|---|---|---|---|---|---|
| ResNet-50 (2015) | bottleneck residual | 3x3 dense (64ch) | 1x1 256->64, 1x1 64->256 | BN + ReLU, post-add | 25.6M / 4.1G / 76.1 |
| ResNeXt-50 32x4d (2016) | split-transform-merge | 32 parallel 3x3 on 4-d | grouped; per-branch 1x1 | BN + ReLU | ~25M / 4.1G / 77.8 (22.2% err) |
| MobileNetV2 (2018) | inverted residual | 3x3 depthwise | 1x1 expand t=6, 1x1 project | BN + ReLU6; linear bottleneck | 3.4M / 300M / 71.7 |
| EfficientNet-B0 (2019) | MBConv + SE | 3x3/5x5 DW | 1x1 expand 6, SE, 1x1 project | BN + Swish | 5.3M / 0.39G / 76.3 (77.1 w/ AA) |
| ConvNeXt-T (2022) | inverted bottleneck | 7x7 depthwise | 1x1 4x expand, 1x1 project | LN + GELU + LayerScale 1e-6 | 29M / 4.5G / 82.1 |
| ConvNeXt V2-B (2023) | ConvNeXt + GRN | 7x7 depthwise | 1x1 4x expand, GRN | LN + GELU + GRN (LayerScale removed) | 89M / 15.4G / 84.6 |
| RepLKNet-31B (2022) | large-kernel block | 31x31 DW (+3x3 reparam) | 1x1 4x expand | BN + GELU | 79M / 15.3G / 83.5 |
| SLaK-T (2022) | sparse decomposed | (51x5 + 5x51) DW, 40% sparse | 1x1 4x | BN + GELU | 30M / 4.8G / 81.5 (120 ep) |
| InternImage-S (2023) | DCNv3 + FFN | 3x3 deformable, G groups, softmax modulation | 1x1 | LN + GELU | 50M / 8G / 84.2 |

Sources: ResNet [1], ResNeXt [2], MobileNetV2 [3], EfficientNet [4], ConvNeXt [5], ConvNeXt V2 [6], RepLKNet [7], SLaK [8], InternImage [9].

### 1.1 ResNet -> ResNeXt: cardinality beats depth and width

ResNeXt keeps the ResNet FLOPs and parameter budget fixed (~4.1 GFLOPs, ~25M) and splits the 3x3 into 32 groups of width 4 ("32x4d"). Result: **22.2% top-1 error vs 23.9% for ResNet-50, a 1.7-point gain at identical complexity** [2]. The paper's summary is the design rule:

> "increasing cardinality is a more effective way of gaining accuracy than going deeper or wider" [2].

The subtle part, and the one that matters for you: ResNeXt's aggregation is a **sum**, but each branch first passes through *its own* 1x1 projection. The paper proves this is mathematically equivalent to concatenating the branch outputs and applying one shared 1x1 (Fig. 3b of [2]). So "sum" is only safe when the summed vectors have already been individually linearly mapped. Your module sums 6 raw channels with a fixed 1/sqrt(6) and no per-channel projection, which is exactly the degenerate case ResNeXt avoids.

### 1.2 MobileNetV2 -> EfficientNet: the inverted bottleneck

MobileNetV2's contribution is the **inverted residual**: expand with 1x1 (t = 6), 3x3 depthwise on the *wide* tensor, project back with 1x1, and **no non-linearity after the projection** ("linear bottleneck"). It costs 3.4M params / 300M MACs for 71.7% [3]. The economics: depthwise separates cost from channel count, so you can run the spatial op at 6x the width for the same FLOPs.

EfficientNet adds SE inside MBConv and **compound scaling** with alpha=1.2, beta=1.1, gamma=1.15 [4]. Its ablated B0 is 76.3% at 5.3M/0.39G; 77.1% with AutoAugment.

**Rule:** expand -> expensive spatial op -> project. The spatial op runs at the *widest* channel count you can afford, and the projection carries the capacity.

### 1.3 ConvNeXt: the ablation ladder is the most useful table in the literature

ConvNeXt is a ResNet-50 progressively mutated into a Swin-shaped ConvNet. Each row is a controlled experiment at ~4.5 GFLOPs [5]:

| Change | Top-1 |
|---|---|
| ResNet-50, modern recipe (300 ep, AdamW) | 78.8 |
| stage compute ratio (3,4,6,3) -> (3,3,9,3) | 79.4 |
| patchify stem (4x4, stride 4) | 79.5 |
| ResNeXt-ify (depthwise) + 4x inverted bottleneck | 80.5 -> 80.6 (FLOPs 4.6G) |
| move the depthwise conv before the expansion | 79.9 (FLOPs 4.1G) |
| 3x3 -> 7x7 depthwise | **80.6** |
| remove 2 of the 3 BN layers | 81.4 |
| BN -> LayerNorm | 81.5 |
| separate 2x2 stride-2 downsampling | **82.0** |

The final block, which you should treat as the reference design:

    x -> 7x7 depthwise conv -> LayerNorm -> 1x1 (4x) -> GELU -> 1x1 -> LayerScale(1e-6) -> + x

Two details are load-bearing:

* The 7x7 conv runs on the **narrow** tensor (96 channels in stage 1), because the paper explicitly moves the depthwise op *before* the expansion "so that the complex/inefficient modules ... will have fewer channels" [5].
* **LayerScale** multiplies the branch by a per-channel learnable vector initialised at **1e-6** [5][11], so the branch starts as a no-op. This is the same trick as your gamma = 0.1, but five orders of magnitude more conservative, and it is applied *after* the branch has been normalised.

### 1.4 ConvNeXt V2: GRN + FCMAE

Adds Global Response Normalization after the expansion MLP, drops LayerScale as redundant, and pre-trains with sparse-conv masked autoencoding. ConvNeXt V2-B: 89M / 15.4G / **84.6** vs 83.7 for the identically-trained supervised baseline (+0.9) [6]. Details in Section 3.

### 1.5 RepLKNet -> SLaK -> InternImage: the large-kernel branch of the family

* **RepLKNet** replaces 7x7 with 31x31 depthwise, adds a parallel 3x3 that is fused at inference (structural re-parameterization), and keeps BN after every conv: 79M / 15.3G / 83.5 [7].
* **SLaK** shows 31x31 is roughly the ceiling for *dense* kernels, then reaches 51x51 by (a) decomposing the square kernel into two parallel rectangles (51x5 and 5x51) and (b) training with dynamic sparsity (~40%) [8].
* **InternImage** gives up on explicit large kernels: a 3x3 **deformable** conv with shared 1x1 weights, per-group offsets, and **softmax-normalized modulation over the K sampling points** reaches 84.2 at 50M/8G and scales to billion-parameter models [9]. Its stated reason for 3x3 + offsets over 31x31: "DCNv3 only needs a 3x3 kernel to learn long-range dependencies, which is easier to be optimized and avoids extra auxiliary techniques such as re-parameterizing" [9].

**The lineage in one sentence:** every generation moved *capacity* into 1x1 channel projections and kept the spatial operator cheap, normalized, and residual: depthwise (ConvNeXt), re-parameterized (RepLKNet), sparse-decomposed (SLaK), or deformable (InternImage). None of them made the spatial operator the sole carrier of channel interaction.

---

## 2. Large kernels: what is actually known about training them

### 2.1 RepLKNet's five guidelines (with the numbers)

RepLKNet is the only paper that systematically ablates "how do I make a huge kernel train" [7]:

1. **Large kernels must be depthwise.** Going from kernel sizes [3,3,3,3] to [31,29,27,13] costs only **+18.6% FLOPs and +10.4% params** because the 1x1s dominate. A dense 31x31 with C_in = C_out = C would cost C times more parameters than the depthwise version (about 100x at 96 channels), which is why no large-kernel model uses dense kernels.
2. **The identity shortcut is not optional.** Replacing all 3x3 DW in MobileNetV2 with 13x13: **with** shortcuts 71.76 -> 72.53; **without** shortcuts 68.67 -> **53.98** [7, Table 2]. A large kernel without a residual path destroys the model.
3. **Re-parameterize with a small kernel.** 9x9: 72.67 -> 73.09 (+0.42); 13x13: 72.53 -> **73.24** (+0.71); and 9->13 *degrades* without re-param but improves with it [7, Table 3]. The small kernel is a parallel 3x3 whose BN folds into the large kernel at inference, so it is free at test time. With 73M pre-training images re-parameterization can be dropped entirely [7].
4. **Large kernels help downstream far more than ImageNet.** 3x3 -> 9x9 gives +1.33% ImageNet but +3.99% Cityscapes mIoU [7].
5. **A 13x13 kernel still helps on a 7x7 feature map** [7].

Two remarks in that paper matter for a *dynamic* kernel:

* On efficiency: conventional 3x3 depthwise has a "low ratio of computation vs. memory access cost"; but "in a DW 11x11 kernel, each time we load a value from the feature map, it can attend at most 121 multiplications, while in a 3x3 kernel the number is only 9" [7]. Large depthwise kernels are *more* GPU-friendly than small ones, not less.
* Off-the-shelf PyTorch handles large DW convs badly; the authors' optimized kernel cut the DW latency share from **49.5% to 12.3%** [7].

### 2.2 SLaK: where dense large kernels stop working

ConvNeXt-T, 120 epochs, ImageNet-1K [8, Tables 1-2]:

| Kernel recipe | Top-1 | Params | FLOPs |
|---|---|---|---|
| 7x7 (baseline) | 81.0 | 29M | 4.5G |
| 31x31, naive | 80.5 | 32M | 6.5G |
| 31x31, + RepLKNet re-param | **81.5** | 32M | 6.1G |
| 51x51, naive | 80.4 | 38M | 9.4G |
| 61x61, naive | 80.3 | 43M | 11.6G |
| 51x51, decomposed (51x5 + 5x51) | **81.5** | 31M | 5.4G |
| 51x51, sparse decomposed | 80.5 | 18M | 2.9G |
| 51x51, sparse decomposed + 1.3x width | 81.5 | 30M | 4.8G |

Three lessons: (i) **naively enlarging the kernel makes things worse** (80.5, 80.4, 80.3 are all below the 7x7 baseline of 81.0); (ii) the fix is *optimization*, not capacity (re-param recovers +1.0); (iii) a 51x51 kernel is already ~global on a 224x224 input after the 4x stem, and locality is lost, which is why the decomposition keeps a parallel 5x5 [8].

### 2.3 InternImage: replace the large kernel with a *sampled* one

DCNv3 (their Eq. 2) is:

    y(p0) = sum_{g=1..G} sum_{k=1..K} w_g * m_gk * x_g(p0 + p_k + dp_gk)

with w_g a **shared** 1x1 projection per group (not per sampling point), dp_gk a per-group offset, and m_gk **softmax-normalized over the K sampling points**. The three changes vs DCNv2 are: share weights across sampling points (this is what makes it scalable), add groups (multi-head), and replace sigmoid modulation with softmax "so the sum of the modulation scalars is constrained to 1, which makes the training process of models at different scales more stable" [9].

That last sentence is the most transferable idea in the paper for you: **constrain the sum of the kernel's weights**, do not let it float. InternImage-T is 30M / 5G / 83.5, S is 50M / 8G / 84.2, B is 84.9 [9].

### 2.4 What this implies for a *dynamic* 28x28 kernel

Static large kernels need depthwise factorization, a small-kernel side path, a norm after the conv, and a residual. A dynamic kernel (kernel = activation) needs all of that **plus** control of the kernel's own scale, because the kernel is now data and its norm is not controlled by initialization.

Do the variance arithmetic for your module. For a correlation with K taps between unit-variance operands, std(out) = sqrt(K) * std(in):

* Scan 1: K = 28*28 = 784 -> gain **28x**.
* Scan 2: K = 73*73 = 5329 -> gain **73x**.
* Two scans in series: **28 * 73 = 2044x**, before any GELU attenuation.

Your measured 162x is about 0.08 of that, which is what you would expect from a small image init (std ~0.02) plus GELU half-rectification (GELU(x) ~ x for x > 3 and ~ 0 for x < -3) [46]. Two equivalent fixes:

* **Init:** std(M1) = 1/sqrt(784) = 0.036, std(M2) = 1/sqrt(5329) = 0.0137. This is just He init for a 784/5329-tap filter, applied to image tensors.
* **Normalize (better):** put a LayerNorm/GroupNorm after each scan, and divide the token code by its own norm so ||A|| = sqrt(784). Then the branch scale is independent of both the images and the token, and gamma becomes meaningful again.

The dynamic-kernel literature agrees that the *kernel* needs normalizing, not just the output: PAC softmax-normalizes its per-pixel kernel weights over the neighbourhood [17]; DCNv3 softmax-normalizes modulation over sampling points [9]; CARAFE normalizes its reassembly kernel before use [16].

---

## 3. Global Response Normalization (ConvNeXt V2): exact formula and what it fixed

### 3.1 The mechanism

GRN takes X in R^{H x W x C} and does three things [6, Sec. 4]:

1. **Global feature aggregation.** gx in R^C with gx_i = ||X_i||_2, the L2 norm of channel i over all spatial positions. (They tried global average pooling and it "did not perform well in our case"; L2 was best, L1 gave 84.3 vs 84.6.)
2. **Feature normalization (divisive).** N(X)_i = ||X_i|| / ( (1/C) * sum_j ||X_j|| + 1e-6 ). This is a *relative* channel importance: the mean of N over channels is 1 by construction.
3. **Feature calibration.** X_i <- X_i * N(X)_i.

The final layer, with two learnable per-channel vectors initialised to **zero** and a residual:

    X_i = gamma_i * X_i * N(X)_i + beta_i + X_i

PyTorch, three lines (their Algorithm 1):

    gx = torch.norm(X, p=2, dim=(1,2), keepdim=True)      # (N,1,1,C)
    nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)      # (N,1,1,C)
    return gamma * (X * nx) + beta + X

Because gamma and beta start at zero, GRN is an identity at initialisation. In ConvNeXt V2 it is inserted right after the dimension-expansion MLP (the 4x-wide tensor), and **LayerScale is removed** because "LayerScale becomes unnecessary when GRN is applied" [6].

### 3.2 Why: "feature collapse"

The motivating observation is exactly your failure mode. In an FCMAE-pretrained ConvNeXt-Base they saw "many dead or saturated feature maps and the activation becomes redundant across channels", "mainly observed in the dimension-expansion MLP layers" [6]. They quantify it with a mean pairwise cosine distance across channels:

    d(X) = (1/C^2) * sum_i sum_j (1 - cos(X_i, X_j)) / 2

and show the FCMAE ConvNeXt's diversity collapsing with depth, while the GRN model stays flat and resembles an MAE-trained ViT [6, Fig. 4].

### 3.3 The ablation table (ConvNeXt-Base, ImageNet-1K fine-tune)

All numbers from [6, Table 2]:

| Variant | Top-1 |
|---|---|
| Baseline (no GRN) | 83.7 |
| Aggregation = global avg pool | 83.7 |
| Aggregation = L1 norm | 84.3 |
| Aggregation = L2 norm | **84.6** |
| Normalizer = z-score of the channel norms | 84.5 |
| Normalizer = 1 / (sum of channel norms) | 83.8 |
| Normalizer = channel norm / sum of channel norms | 84.6 |
| GRN **without** residual skip | 84.0 |
| GRN with skip | **84.6** |
| LRN instead of GRN | 83.2 |
| BatchNorm instead of GRN | **80.5** |
| LayerNorm instead of GRN | 83.8 |
| SE block instead | 84.4 (109M params vs 89M) |
| CBAM instead | 84.5 (109M) |
| GRN | **84.6** (89M) |
| GRN dropped at fine-tune time | 78.8 |
| GRN added only at fine-tune time | 80.6 |

Three conclusions that matter for you:

* **Divisive normalization across channels is worth +0.9 top-1** (83.7 -> 84.6), is parameter-free, and beats SE (84.4) and CBAM (84.5) by 0.2 and 0.1 points while using 20M *fewer* parameters (89M vs 109M).
* **BN in that slot is catastrophic (-3.2).** A per-channel affine normalization destroys the relative channel scale that this block depends on.
* **GRN only works if it is present during pre-training** (drop at fine-tune: 78.8). It shapes the representation during learning; it is not a post-hoc repair.

### 3.4 Is it applicable to a channel sum?

Partly, and the caveat is important.

**Where it helps:** if the 6 channels have *unequal* norms (some dead, one dominant), GRN rescales them to comparable magnitude and creates competition, so the sum stops being dominated by one channel. Applied to Y (28x28x6) before the sum, it costs 12 parameters and two reductions. Applied to H (73x73x6) before scan 2, same.

**Where it cannot help:** GRN's gate is a function of the *norm* of each channel. If the six channels are already nearly identical (your rank-1 case), then all six norms are equal, N(X)_i = 1 for all i, and GRN is the identity map. GRN *prevents* collapse during training; it does not *undo* it. In ConvNeXt V2 the collapse it prevents happens in a 4x-expanded 3072-channel MLP, where there is room for channels to specialize; with C = 6 and a scalar readout (Section 4.1) there is much less pressure to specialize in the first place.

**Practical form for you:** GRN on H before scan 2 and on Y before the sum, gamma/beta zero-init, plus the symmetry-breaking change in Section 9 (R2). GRN alone will be a no-op on a collapsed tensor.

---

## 4. Channel mixing and multi-branch aggregation

### 4.1 The structural problem with your readout

Your module computes

    R = gamma * eta * (1/sqrt(6)) * sum_{c=1..6} Y_c ,   Y_c in R^{28x28}

and the branch output is a *single* 784-d map. Consider any linear channel mixing W in R^{6x6} applied after scan 2. Then

    sum_d W[d,c] Y_c  summed over d  =  sum_c (sum_d W[d,c]) Y_c  =  sum_c w_c Y_c

so the 6x6 matrix collapses to a 6-vector. **A learned linear mixer at the output buys 6 parameters, not 36.** The same is true of a 1x1 conv 6->1. Consequently:

* The loss has no incentive to make the six channels different. The optimal solution is for all six to compute the same best map (then the sum is 6x that map, which gamma absorbs).
* Because dL/dY_c is *identical* for all c (= (1/sqrt(6)) dL/dR), the six branches receive the same gradient signal. Any initial asymmetry decays; the fixed point is Y_1 = ... = Y_6. **Rank-1 is the fixed point of this architecture, not an accident.**

This is precisely the configuration ResNeXt avoids. There, the sum is over W_c * f_c(x) with a *different* W_c per branch, so dL/df_c = W_c^T dL/dy differs across branches and the branches are pushed apart [2].

**The fixes that actually change the fixed point** (all in Section 9):

1. Put the mixing *between* the scans (mix H, then scan), where it changes what each channel computes, and/or
2. Make the readout **token-dependent**: g_c = softmax_c(MLP(pool(A))) and R = sum_c g_c Y_c. Now different tokens read different channels, so specialization pays, and
3. Give each channel a **structurally different** operator (different dilation, different sampling offset, different scale), so Y_c live in different function spaces even with identical gradients.

A decorrelation *loss* (Barlow/VICReg style, Section 9 R7) is the only other lever, but it fights the architecture: it will add diversity the readout cannot use unless (2) or (3) is also present.

### 4.2 What the literature says about sum vs concat vs gate

| Aggregation | Where | Mechanism | Evidence |
|---|---|---|---|
| Sum of **unprojected** branches | (your module) | symmetric, no per-branch parameters | no paper advocates this; it is the degenerate ResNeXt form |
| Sum after **per-branch 1x1** | ResNeXt [2] | each branch owns an expansion matrix | +1.7 top-1 over ResNet-50 at equal FLOPs |
| **Concat + 1x1** | Inception [12][13], ResNeXt Fig. 3b | learned fusion, cost grows with C | mathematically equivalent to the above |
| **Sigmoid channel gate** | SE [14] | global-avg-pool -> FC(r=16) -> sigmoid, per channel | ILSVRC-2017 winner, 2.251% top-5 |
| **Softmax branch gate** | SKNet [15] | pool -> FC -> softmax over branches of different kernel size | adaptive receptive field, beats ResNeXt at lower complexity |
| **Divisive normalization, no params** | GRN [6] | gx / mean(gx) | 84.6 @ 89M vs SE 84.4 @ 109M |
| **Multiplicative gating, split channels** | gMLP [26] | Z = f(X) * sigmoid(spatial-proj(g(X))) | matches transformers on vision |
| **Gated depthwise FFN** | Restormer GDFN [27] | GELU(W1 X) * (W3 X with 3x3 DW) -> W2 | standard in restoration transformers (HAT etc.) |
| **Gated multi-scale aggregation** | FocalNet [28], HorNet [29], MogaNet [30] | per-token gates over multi-scale context | FocalNet-T 82.3, -B 83.9 |

The consistent finding: **gating beats plain summation because it makes the mixture weights input-dependent**; but the *parameter-free divisive* form (GRN) beat the *learned* forms (SE, CBAM) in the one head-to-head at matched capacity [6]. Gating is not automatically better; what matters is that the gate is computed per input and that it creates competition between channels.

---

## 5. Normalization for ConvNets, and normalizing the *branch*

### 5.1 BN vs LN vs GN vs RMSNorm

| Norm | Statistics over | Batch-dependent | Notes |
|---|---|---|---|
| BatchNorm [10] | (N, H, W) per channel | yes | ConvNet default for a decade; error grows fast at small batch |
| LayerNorm [22] | C at each (n, h, w) | no | Transformer default; ConvNeXt's choice |
| GroupNorm [21] | (C/G, H, W) per sample | no | G = 32 default; **10.6% lower error than BN at batch size 2**, comparable at typical batch |
| RMSNorm [23] | C, no mean subtraction | no | cheaper LN variant, standard in LLMs |
| GN with G=1 (LayerNorm over C,H,W) | all of (C, H, W) per sample | no | normalizes the whole per-token tensor to unit variance; see below |

**Why ConvNeXt uses LN.** The paper is explicit: directly swapping BN for LN in a ResNet hurts, but after the other modernisations "our ConvNet model does not have any difficulties training with LN; in fact, the performance is slightly better", 81.4 -> 81.5 [5]. The reasons that generalise: LN is batch-independent (no cross-example leakage), it matches the transformer block the architecture is copying, and it gives a per-position normalisation that does not need spatial reduction.

**For your module**, the most useful variant is the one ConvNeXt actually uses: LN over the channel dimension at each spatial position, i.e. for a (6, 73, 73) tensor, normalise the 6 values at every (h, w). That preserves spatial contrast and kills the per-position magnitude. If you want a harder guarantee on ||R||, use GN with G=1, which normalises the entire 6 x 73 x 73 token tensor to unit variance and therefore makes the branch scale completely independent of the images.

### 5.2 Is there a ConvNet "pre-norm residual with a normalized branch"?

Yes, and it is the single most relevant prior art for your gamma problem.

* **NFNets** [19] write the residual block as x_{i+1} = x_i + alpha * f_i(x_i / beta_i), with a small constant alpha (0.2 in their released configs **[unverified value]**) and beta = 1, and make f's output unit-variance at init via **Scaled Weight Standardization**: W_hat = (W - mu)/sigma * gamma / sqrt(N), where N is fan-in. That is exactly "pre-norm the branch input, scale the branch output, and make the branch unit-variance by construction".
* **ReZero** [20] uses x_{i+1} = x_i + alpha * f(x_i) with alpha initialised to **0**, which "satisfies initial dynamical isometry" and converges 56% faster on a 12-layer Transformer; it enables 120-layer Transformers and thousands of fully connected layers.
* **LayerScale** [11] generalises the scalar to a per-channel vector, initialised at 1e-6 (deep models) or 1e-4. ConvNeXt uses 1e-6 [5].
* **DeepNorm** [24] goes further: x = LN(alpha * x + G(x)) with a theoretically derived alpha and init, which is what lets them train 1000-layer Transformers.

The pattern: **normalize inside the branch, scale the branch output with a small (often zero) initialised parameter, keep the residual path un-normalized.** Your gamma is the right idea with the wrong placement: it is compensating for an un-normalized branch, so it must be tiny, and every gradient into M1/M2 is multiplied by that tiny value.

---

## 6. What 20-100M-parameter architectures actually achieve, and what buys the efficiency

### 6.1 The table

All numbers are ImageNet-1K top-1 from the cited paper, at 224x224 unless noted.

| Model | Params | FLOPs | Top-1 | What bought the efficiency |
|---|---|---|---|---|
| MobileNetV2 [3] | 3.4M | 300M | 71.7 | depthwise separable + inverted bottleneck (t=6) |
| EfficientNet-B0 [4] | 5.3M | 0.39G | 76.3 (77.1 w/ AA) | MBConv + SE + compound scaling |
| ResNet-50 [1] | 25.6M | 4.1G | 76.1 | dense 3x3 bottleneck |
| ResNeXt-50 32x4d [2] | ~25M | 4.1G | 77.8 | cardinality 32 |
| RegNetY-8.0GF [38] | 39.2M | 8.0G | 79.9 | design-space search, quantized linear widths |
| EfficientNetV2-S [39] | 24M | 8.8B | 83.9 | Fused-MBConv in early stages + progressive training |
| Swin-T [5] | 28M | 4.5G | 81.3 | window attention |
| ConvNeXt-T [5] | 29M | 4.5G | 82.1 | 7x7 DW + inverted bottleneck + LN |
| InternImage-T [9] | 30M | 5G | 83.5 | DCNv3 (deformable, 3x3, softmax modulation) |
| ConvNeXt-S [5] | 50M | 8.7G | 83.1 | - |
| **InternImage-S [9]** | **50M** | **8G** | **84.2** | best accuracy at the 50M point among verified entries |
| RepLKNet-31B [7] | 79M | 15.3G | 83.5 | 31x31 DW + re-param |
| ConvNeXt-B [5] | 89M | 15.4G | 83.8 | - |
| ConvNeXt V2-B [6] | 89M | 15.4G | 84.6 | + GRN + FCMAE pre-training |
| InternImage-B [9] | **[unverified]** | **[unverified]** | 84.9 | DCNv3 |

Reading the table at your scale (~50M): changing the operator from ConvNeXt's 7x7 DW to DCNv3 moves accuracy from 83.1 to 84.2 at the *same* 50M parameters and *fewer* FLOPs (8.7G -> 8G). That is roughly the same gain as going from 29M to 50M ConvNeXt parameters (82.1 -> 83.1). **At fixed parameter count, the operator is worth about as much as 1.7x more width -- and it is free in parameters.** Note that RegNetY-8GF's 79.9 is a 100-epoch result, not comparable to the 300-epoch numbers around it.

### 6.2 The seven efficiency levers, in order of measured payoff

1. **Depthwise separable convolution.** MobileNetV2's cost model: for k=3, a depthwise-separable block is 8-9x cheaper in FLOPs than the dense equivalent at the same channel count [3]. This is what makes everything else affordable.
2. **Inverted bottleneck.** Run the spatial op at 4-6x width for free; put the capacity in the 1x1s. ConvNeXt-T hits 82.1 at 4.5 GFLOPs this way [5].
3. **Cardinality / grouping.** ResNeXt: +1.7 points at constant FLOPs by splitting into 32 groups of 4 channels [2].
4. **Compound scaling.** EfficientNet: scale depth/width/resolution jointly (alpha=1.2, beta=1.1, gamma=1.15), not one at a time [4]. RegNet's lesson is complementary: the *shape* of the width profile (a quantized linear rule) matters more than the total [38].
5. **Structural re-parameterization.** RepVGG trains a multi-branch block and fuses it into a single 3x3 at inference, reaching "over 80% top-1" for a plain VGG-style model and running "83% faster than ResNet-50 ... with higher accuracy" on a 1080Ti [40]. RepLKNet uses the same trick to make 31x31 trainable [7].
6. **Deformable sampling.** InternImage gets the best accuracy per parameter in the 30-50M band by replacing the large kernel with 3x3 + offsets; the operator "only needs a 3x3 kernel to learn long-range dependencies, which is easier to be optimized" [9].
7. **Large kernels at narrow width.** ConvNeXt puts the 7x7 on the 96-channel tensor, not the 384-channel one; that is why a 7x7 costs almost nothing [5].

### 6.3 Depthwise vs dense at small widths: what practitioners actually say

Three consistent statements, and they point in different directions depending on kernel size:

* **EfficientNetV2**: "Depthwise convolutions have fewer parameters and FLOPs than regular convolutions, but they often cannot fully utilize modern accelerators" -- which is why they replace MBConv with **Fused-MBConv** (a dense 3x3 + 1x1) in the early stages [39].
* **RepLKNet**: the reason is arithmetic intensity. A 3x3 DW conv does 9 MACs per loaded value; an 11x11 does 121. "According to the roofline model, the actual latency should not increase as much as the increasing of FLOPs when kernel size becomes larger" [7]. Depthwise is bad at k=3 and fine at k=11+.
* **MobileOne**: FLOPs and parameter count "may not correlate well with latency"; they measure on-device latency directly and design around it [18].

**Translated to your module:** your effective kernel is 784 taps (scan 1) and 5329 taps (scan 2), so arithmetic intensity is not the problem -- the problem is that a *per-token* kernel cannot be expressed as a standard convolution at all. The practical trick is to exploit that M1 and M2 are **static across tokens**: precompute the im2col patch matrix of M1 once per optimizer step (shape 73*73 x 784 x 6, i.e. 4.2M floats = 16 MB per channel-set) and then scan 1 becomes one GEMM of (5329 x 784) against a (784 x T) batch of token codes. Scan 2 is the same trick with M2's patches (784 x 5329 per channel, 4.2M floats = 16 MB, or 100 MB for 6 channels). Both scans are then compute-bound GEMMs, and the images' gradients fall out of the same GEMM. This alone can be a large constant-factor speedup and is worth doing before any architecture change. **[This is my analysis, not a citation.]**

### 6.4 What your module costs today

* Scan 1: 6 channels x 73^2 outputs x 784 taps = **25.07M MAC/token/layer**.
* Scan 2: 6 channels x 28^2 outputs x 5329 taps = **25.07M MAC/token/layer**.
* Total: **50.1M MAC/token/layer**, i.e. 200M MAC/token for 4 layers.
* A 784-d transformer layer with a 4x FFN costs 4d^2 + 2*d*4d = 2.46M + 4.92M = **7.4M MAC/token**.
* So the memory module is **~6.8x the compute of the rest of the stack**, and the images are 4.79M / 50M = **9.6% of the parameters**.

You are spending 87% of the compute on 10% of the parameters. That asymmetry is the reason every failure mode shows up here first, and it is the argument for making the module cheaper (R9) rather than wider.

---

## 7. Dynamic / per-sample kernels in vision

| Method | What is dynamic | Channel mixing inside the kernel application? | Kernel normalization | Notes |
|---|---|---|---|---|
| Dynamic Filter Networks [31] | entire filter generated by a filter-generating net | yes (full C_in x C_out) | none explicit | per **sample**, not per token |
| CARAFE [16] | k_up x k_up reassembly kernel per output position | **no** (applied per channel group) | softmax over the kernel | upsampling operator; +1.2 to +1.8 points on detection/segmentation |
| PAC [17] | per-pixel kernel weights from local pixel features | **yes** (a dense W is applied to x_j inside) | **softmax over the neighbourhood** | drop-in conv replacement |
| Dynamic Convolution [32] | attention over K=4 static kernels | yes | softmax over K | per sample; +2.9% top-1 on MobileNetV3-Small at +4% FLOPs |
| DCNv2 [33] | offsets + per-point modulation | yes (dense W) | sigmoid, per point | modulation not normalized across points |
| DCNv3 [9] | offsets + per-group modulation | yes (shared 1x1 per group) | **softmax over the K points** | the normalization is what made it scale |
| Lambda layers [25] | per-query-token linear function over context | yes | softmax over context positions | per-token weights, matrix not image |
| Synthesizer [36] | attention weights generated from tokens | n/a | - | shows token-token dot products are not essential |

Three generalisations:

1. **Every one of these keeps a static, learned channel-mixing matrix (W or w_g) and makes only the spatial part dynamic.** None of them lets the dynamic content be the only path between channels. Your module does the opposite: the images are dynamic in space, and the channels are combined by a *fixed* sum. That is the structural difference that produces rank-1.
2. **The ones that scale normalize the kernel.** PAC: softmax over neighbours. DCNv3: softmax over sampling points ("the sum of the modulation scalars is constrained to 1 ... makes training more stable"). CARAFE: normalized reassembly kernel. This is the direct precedent for normalizing A and M.
3. **Per-token is rarer than per-sample, and it is harder.** Dynamic Filter Networks and Dynamic Convolution are both per-sample (one kernel per image), because per-token kernels multiply the kernel-generation cost by the sequence length. You are in the per-token regime, which is why the stabilization tricks (normalization, a static side path, gating) matter more, not less.

---

## 8. "A token carries a spatial map" -- does anyone else do this?

**Short answer: I could not find a mainstream vision, video, or vision-language architecture that keeps a per-token H x W feature map and uses it as a convolution kernel over a learned image.** Video transformers (ViViT, TimeSformer, VideoMAE) and VL models tokenize to 1-D vectors and mix with attention -- I state this from general knowledge of those architectures, not from a citation I verified in this session; the negative claim is about the pattern, not about any one paper; MLP-Mixer's token-mixing MLP shares weights *across* tokens, which is the transpose of what you do. I am marking this as a genuine gap in the literature rather than a claim that nothing exists -- see the caveat in Section 11.

The nearest precedents, in order of closeness:

1. **Lambda layers** [25]: each query token produces its own linear function (a "lambda") that is applied to the context. This is per-token weights, but a matrix applied to a set of vectors rather than an image convolved with an image. Headline: "LambdaResNets ... 3.2-4.4x faster than the popular EfficientNets" at comparable accuracy.
2. **Fast Weight Programmers** [34]: a network emits *weight updates* per token, and the paper proves linear transformers are a special case. This is the theoretical frame for "the token writes the weights".
3. **Hypernetworks** [35]: one network generates the weights of another. Per-sample or per-layer, not per-token.
4. **Dynamic Filter Networks** [31] and **Synthesizer** [36]: per-sample filters, and token-generated attention weights respectively.
5. **Deformable convs** [33][9]: per-*position* sampling geometry, but static channel weights.

**Why this matters for your debugging:** "weights that are activations" is exactly the setting of fast-weight/hypernetwork methods, and the tricks that make that setting work are well established: normalize the generated weights, keep the generated part *additive* on top of a static weight, and gate the output. Your module currently does none of the three. That is a more useful framing than "the images are not learning", because it points at concrete mechanisms (R6, R8, R10).

---

## 9. Ranked architectural changes for the memory module

Ranking is by (expected effect on the measured failures) / (implementation cost), with dependencies respected: R1 must come before anything that assumes gamma is meaningful, R2 before R7.

### R1. Normalize inside the branch, and normalize the kernel
**Mechanism.** After scan 1, apply LayerNorm over the 6 channels at each of the 73x73 positions (ConvNeXt-style), then GELU. After scan 2, apply LayerNorm again before the channel reduction. Separately, make the token code unit-norm: A_hat = A * sqrt(784) / (||A||_2 + eps), so the kernel has fixed L2 norm regardless of the residual scale. Replace the 1/sqrt(6) with a learned per-channel LayerScale gamma_c (init 0.1) and a global eta.
**Why it addresses the 162x.** It removes the two sqrt(K) gain stages entirely (28 * 73 = 2044); the branch output is unit-variance by construction at every layer, and ||R||/||res|| becomes a function of gamma only. It also removes the need for gamma = 0.027, which is what currently attenuates every gradient into M1/M2 by 37x.
**Cost.** 0 parameters (LN has 2x6 per site if affine), ~0 FLOPs (two reductions over 6x73x73 and 6x28x28 per token).
**Citation.** ConvNeXt puts LN directly after the 7x7 depthwise [5]; RepLKNet puts BN after every conv [7]; InternImage's block is LN + FFN around DCNv3 [9]; NFNet makes the branch unit-variance at init by construction [19].

### R2. Make the readout token-dependent (gated sum instead of fixed sum)
**Mechanism.** Compute 6 gate logits per token from the token code, g = softmax_c( Wg * pool(A) + bg ), with Wg in R^{6x784} (4.7k params) or from a pooled statistic of Y itself (SE-style, cheaper). Then R = sum_c g_c * Y_c, followed by gamma_c. Optionally make the gate per-position (a 6-channel 1x1 conv on Y -> softmax) rather than per-token.
**Why it addresses rank-1.** With a fixed sum, every channel receives the identical gradient and the rank-1 configuration is the fixed point (Section 4.1). A token-dependent gate means different tokens read different channels, so specialization reduces loss; the fixed point moves to a diverse solution. It also gives the 6x6 mixing 36 effective parameters (one row per gate), which a post-sum 6x6 cannot (Section 4.1).
**Cost.** 4.7k params, ~5k MAC/token (vs 50M) -- negligible.
**Citation.** SKNet's softmax attention over branches [15]; SE's sigmoid channel gate [14]; Dynamic Convolution's attention over kernels [32]; ConvNeXt V2's finding that a *parameter-free* channel-competition operator beat SE and CBAM at 20M fewer parameters [6].

### R3. Give the six channels structurally different operators
**Mechanism.** In scan 1, give channel c dilation d_c (e.g. 1, 2, 3, 1, 2, 3) or a per-channel offset (a 2-tap offset head); in scan 2, give each channel a different stride phase or a different kernel crop of M2. Keep a per-channel scale gamma_c.
**Why it addresses rank-1.** Even with identical gradients, channels with different receptive fields cannot produce identical outputs. This is the cheapest way to guarantee diversity *without* relying on the loss to want it.
**Cost.** 0 params for dilation; ~2 x 6 x 784 for offsets if learned per token; gamma_c is 6 params.
**Citation.** InternImage's multi-group DCNv3, where "different groups on a single convolution layer can have different spatial aggregation patterns" [9]; dilated convolution [41]; ResNeXt's cardinality argument [2].

### R4. Add a parallel static 3x3 depthwise conv to each scan (structural re-parameterization)
**Mechanism.** F = conv(A, M1) + DWConv3x3(A); Y = conv(H, M2) + DWConv3x3(H). The 3x3 branch is an ordinary learnable conv whose BN (or scale) can be folded into the image kernel at inference, so the deployed model is unchanged in shape.
**Why it addresses the optimization failure.** This is RepLKNet's Guideline 3, and it is the single best-evidenced fix for "a huge kernel will not train": 13x13 with a parallel 3x3 goes 72.53 -> 73.24, and 9->13 stops degrading [7]. The small kernel learns the local, easy part of the function first; the image kernel then only has to learn the residual. It also directly attacks "M1/M2 stay random-matrix-like", because the image now receives a gradient that is not the only path to the output.
**Cost.** 54 params (6 out channels x 3x3), 6 x 784 x 9 = 42k MAC/token, i.e. 0.17% of the scan cost.
**Citation.** RepLKNet [7]. The converse evidence is just as strong: without an identity shortcut, a 13x13 kernel drops MobileNetV2 from 68.67 to 53.98 [7].

### R5. GRN on the 6-channel tensors, trained from scratch
**Mechanism.** The exact ConvNeXt V2 GRN (Section 3.1), with gamma/beta zero-init, applied to H before scan 2 and to Y before the reduction. Requires the branch to be normalized first (R1), otherwise the norms are dominated by the sqrt(K) scale and the gate saturates.
**Why.** It is the only parameter-free operator with a controlled ablation showing +0.9 top-1 over a strong baseline and a win over SE/CBAM at lower parameter count [6]. It creates channel competition, which is the thing your fixed sum lacks.
**Cost.** 24 params, 2 reductions.
**Caveat.** It is a no-op on an already-collapsed tensor (all norms equal -> gate = 1). It must be present during training, not bolted on at the end (drop-at-fine-tune costs 5.8 points [6]).

### R6. Fix the MLP init, and move the channel mixing between the scans
**Mechanism.** The 6->24->6 MLP sits between the scans, which is the right place, but if both layers are zero-initialised then dL/dW1 = 0 at step 0 and the MLP only starts learning after W2 has moved. Use He init for W1 and zero-init only W2 (standard residual practice). Then add an explicit 6x6 mixing of H before scan 2 (36 params, real channel mixing) rather than after scan 2 (where it degenerates to 6).
**Why.** Restores the MLP's gradient at step 0 and gives the channels a genuine learned mixing matrix in the only position where it has full rank.
**Cost.** 36 params.
**Citation.** Residual/zero-init-last practice is standard; the "sum after per-branch projection" equivalence is ResNeXt Fig. 3 [2].

### R7. Decorrelation regularizer on the six channel maps
**Mechanism.** Per batch, compute Z = Y reshaped to (6, N) and centred; C = Z Z^T / (N-1); add lambda * sum_{i != j} C_ij^2 to the loss (Barlow/VICReg covariance term), lambda in [0.01, 0.1]. Optionally add a VICReg variance floor to stop channels dying.
**Why.** It is the only change that optimizes the *measured* quantity (the off-diagonal Gram energy) directly. It is also the standard fix for representation collapse in SSL.
**Cost.** 0 params, one 6x6 Gram per step.
**Caveat.** Do R2 or R3 first. Without a readout that can use diversity, this term fights the task loss and will trade accuracy for a prettier spectrum.
**Citation.** Barlow Twins' redundancy-reduction objective [42]; VICReg's variance/covariance terms [43]; Decorrelated Batch Normalization, which whitens activations and reports consistent gains on residual nets [44].

### R8. De-anisotropize the token code across tokens
**Mechanism.** A_t <- A_t - mean_{t in batch}(A_t), then renormalize to unit norm. Optionally whiten with a running covariance (ZCA), as Decorrelated BN does [44].
**Why (hypothesis).** If the residual stream has a large component shared by all tokens -- the usual anisotropy of trained transformers -- then A_t is nearly the same for every token, the "per-token kernel" is effectively static, and the gradient into M1 is a sum of nearly identical outer products, i.e. approximately rank-1. That would explain both "M1/M2 stay random-matrix-like" and the low effective learning. **This is my inference, not a published result for this architecture; measure it first (D4 below).**
**Cost.** 0 params, one reduction over the sequence.
**Citation.** No direct citation for the fix in this setting. The phenomenon (anisotropic contextual representations) is documented for language models; I did not verify a citation for it in this session, so treat it as a hypothesis to test.

### R9. Make the module cheaper: separable / low-rank / spectral token kernels
**Mechanism.** Three options, in increasing novelty: (a) SLaK-style decomposition of the token kernel into two rectangles (28x1 and 1x28 gives 56 taps instead of 784, a 14x saving; a rank-r SVD of A gives 56r); (b) FFT the scan: since M1 and M2 are static, a global correlation can be done as an elementwise product in the frequency domain (GFNet), turning 5329 taps into O(N log N); (c) reduce scan 2 by projecting H from 73x73 to a smaller map before the second scan.
**Why.** You currently spend ~6.8x the compute of the transformer stack on 9.6% of the parameters (Section 6.4). Any of these buys back 3-14x, which you can spend on width or on R2/R4.
**Cost.** Negative (saves FLOPs); (a) adds a small projection if A is not literally separable.
**Citation.** SLaK's decomposition [8]; GFNet's frequency-domain global filter [45]; MobileNetV2's separable cost model [3].

### R10. Fallback: decouple the static filter from the dynamic content
**Mechanism.** Keep M1/M2 as *static* learned images and make the per-token part a modulation: F = conv(A, M1) * m(A) + offsets(A), or simply F = conv(A_static_code, M1) where A is a learned code rather than the residual. This is DCNv3 with the image as the static kernel.
**Why.** It removes the "weights are activations" pathology at a stroke: the kernel is static and well-conditioned, the dynamic part only modulates it, and the channel mixing is a shared 1x1 (Section 7). It costs you the core novelty, so run it as an ablation that tells you how much of the loss gap is the dynamic-kernel idea versus the implementation.
**Cost.** Neutral.
**Citation.** InternImage/DCNv3 [9]; DCNv2 [33]; the general pattern in Section 7 that every scalable dynamic-kernel method keeps a static channel-mixing matrix.

### 9.1 Diagnostics to run before changing anything

These are cheap and they disambiguate the hypotheses above. I would run D1-D4 first; they take minutes and they determine whether R1 alone is enough.

* **D1. Per-stage scale.** Report std(F), std(H), std(Y), and ||R||/||res|| *before* gamma, for each layer. Prediction from the sqrt(K) analysis: std(Y)/std(H) ~ 73 and std(F)/std(A) ~ 28. If the measured ratios are far from these, the images' init is doing something unexpected.
* **D2. Channel statistics, computed consistently.** Report the 6x6 Gram of Y (trace-normalised), the cancellation ratio ||sum_c Y_c|| / sum_c ||Y_c||, and the mean pairwise cosine. **Your two numbers are mutually inconsistent as stated:** for a 6x6 PSD Gram with trace 6 and eigenvalues [3.23, 0.81, 0.58, 0.56, 0.46, 0.36], the smallest possible value of ||sum Y||^2 is lambda_min * ||1||^2 = 0.36 * 6 = 2.16, while sum_c ||Y_c|| <= sqrt(6 * 6) = 6, so the ratio is bounded below by sqrt(2.16)/6 = **0.245**, not 0.013. One of the two measurements must be on a different tensor, a different normalisation, or a different layer. Resolve this before optimising against either number.
* **D3. Symmetry test.** Track cos(M1_c, M1_c') and cos(Y_c, Y_c') across channels during training. If the images converge to each other, the collapse is symmetry-driven (Section 4.1) and R2/R3 are mandatory. If they stay orthogonal but Y collapses, the collapse happens downstream of the images.
* **D4. Anisotropy test.** Compute the mean pairwise cosine of A across tokens in a batch, and the effective rank (participation ratio of the singular values) of the T x 784 matrix of token codes. If cos ~ 0.9+, the per-token kernel is effectively static and R8 applies.
* **D5. Gradient quality, not gradient share.** 4.79M/50M = 9.6% of parameters receiving 9.2% of squared gradient norm (5.3% + 3.9%) is *proportional*, not starved. What matters is signal-to-noise per parameter and the rank of the update. Report per-parameter-group grad RMS relative to the global RMS, and the stable rank of the accumulated update to M1 over 100 steps.
* **D6. Init check.** Print std(M1) and std(M2) at init and compare to 1/sqrt(784) = 0.036 and 1/sqrt(5329) = 0.0137.

---

## 10. If you only change three things

**1. Normalize the branch (R1).** LN after each scan, unit-norm the token code, per-channel LayerScale gamma_c init 0.1, drop the 1/sqrt(6). This is 0 parameters and it is the difference between "the branch is 162x too loud and gamma had to be 0.027" and "the branch is O(1) and gamma is a real knob". It also restores ~30-40x of the gradient scale into M1/M2, which is the precondition for the images to learn anything at all.

**2. Replace the fixed sum with a token-dependent gate (R2).** Six logits per token, softmax, weighted sum. Without this, rank-1 is the loss-minimising configuration and no amount of normalization or regularization will make the six channels specialize. It costs 4.7k parameters.

**3. Add the parallel static 3x3 conv to each scan (R4).** 54 parameters, 0.17% extra FLOPs, and it is the best-evidenced fix in the large-kernel literature for "the big kernel will not train" (RepLKNet: 72.53 -> 73.24 with it; 68.67 -> 53.98 without a shortcut). It gives the image kernels a gradient foothold that does not require them to solve the whole function.

Minimal sketch (PyTorch-like, per layer, one token batch):

    # token code
    A = layernorm(x.view(B, 1, 28, 28))                 # per-token LN
    A = A * (28.0 / A.flatten(2).norm(dim=2).clamp_min(1e-6))[:, :, None, None]

    # scan 1: image as kernel + static side path
    F = conv2d(M1, A, stride=4)         # per token: M1 is the input, A is the 6x1x28x28 weight
    F = F + dwconv3x3(A.expand(-1, 6, -1, -1))          # 54 params, folded at inference
    F = channel_ln(F)                                    # LN over the 6 channels per position
    H = F.gelu()
    H = H + mlp_1x1(H)                                   # 6->24->6, W2 zero-init only
    H = grn(H)                                           # zero-init gamma/beta

    # scan 2
    Y = conv2d(M2, H, stride=9)         # per token: M2 is the input, H is the 6x1x73x73 weight
    Y = Y + dwconv3x3(H)
    Y = channel_ln(Y)
    Y = grn(Y)

    # gated readout
    g = softmax(Wg @ A.flatten(1) + bg, dim=-1)          # B x 6
    R = (g[:, :, None, None] * Y).sum(1)                 # B x 28 x 28
    x = x + eta * gamma_c * R.flatten(1)                 # gamma_c init 0.1

Expected signature after these three: ||R||/||res|| of order 0.1-1 at init (set by gamma), no need for gamma < 0.05, usable LR back at 1e-3, and a channel Gram spectrum that moves away from [3.23, 0.81, ...] toward six comparable eigenvalues. If the spectrum does not move after R1+R2, the collapse is downstream of the readout and D3/D4 will tell you where.

---

## 11. What I could not verify

* **NFNet's alpha = 0.2** is from memory of the released configs, not from text fetched in this session. The paper's existence, headline results (EfficientNet-B7 accuracy up to 8.7x faster to train; 86.5% top-1; 89.2% with 300M labelled images) and the Scaled Weight Standardization mechanism are verified from the abstract [19]; the exact alpha is marked [unverified].
* **InternImage-B parameter count and FLOPs.** I verified 84.9% top-1 from the paper text but not the parameter count, so the table leaves it blank rather than guessing.
* **MaxViT-T and RepVGG-B3 numbers** are deliberately absent. I fetched only their abstracts (MaxViT: 86.5% without extra data; RepVGG: "over 80%" and "83% faster than ResNet-50") and could not verify the per-variant tables, so I did not put unverified numbers in the efficiency table.
* **The "no precedent for per-token image kernels" claim (Section 8)** is a negative search result, not a proof. I searched for per-token dynamic kernels, hypernetwork-generated kernels, and channel-decorrelation methods; I did not do an exhaustive survey of the video/VL literature.
* **The D2 inconsistency** is my arithmetic on your reported numbers, not a measurement. It assumes both numbers were computed on the same tensor with the same trace normalisation; if they were not, there is no contradiction.
* **The "proportional gradient" conclusion (D5)** assumes the 50M total and that 5.3%/3.9% refer to M1 and M2 separately within the whole model. If those percentages are shares *within the memory module*, the conclusion reverses.
* **The GEMM/im2col implementation note (Section 6.3)** is my engineering analysis, not from a paper.
* **R8 (anisotropy)** has no direct citation in this setting; it is a hypothesis with a cheap test.
* **Paper-level caveat:** all accuracy numbers are ImageNet-1K with each paper's own recipe (100 vs 300 vs 600 epochs, with or without pre-training). They are not directly comparable across rows, and none of them is a language-modelling result. Use them for *relative* design signal, not as absolute targets.

---

## 12. References

1. He et al., Deep Residual Learning for Image Recognition, CVPR 2016. https://arxiv.org/abs/1512.03385
2. Xie et al., Aggregated Residual Transformations for Deep Neural Networks (ResNeXt), CVPR 2017. https://arxiv.org/abs/1611.05431
3. Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks, CVPR 2018. https://arxiv.org/abs/1801.04381
4. Tan & Le, EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks, ICML 2019. https://arxiv.org/abs/1905.11946
5. Liu et al., A ConvNet for the 2020s (ConvNeXt), CVPR 2022. https://arxiv.org/abs/2201.03545
6. Woo et al., ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders, CVPR 2023. https://arxiv.org/abs/2301.00808
7. Ding et al., Scaling Up Your Kernels to 31x31: Revisiting Large Kernel Design in CNNs (RepLKNet), CVPR 2022. https://arxiv.org/abs/2203.06717
8. Liu et al., More ConvNets in the 2020s: Scaling up Kernels Beyond 51x51 using Sparsity (SLaK), ICLR 2023. https://arxiv.org/abs/2207.03620
9. Wang et al., InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions, CVPR 2023. https://arxiv.org/abs/2211.05778
10. Ioffe & Szegedy, Batch Normalization, ICML 2015. https://arxiv.org/abs/1502.03167
11. Touvron et al., Going Deeper with Image Transformers (CaiT / LayerScale), ICCV 2021. https://arxiv.org/abs/2103.17239
12. Szegedy et al., Going Deeper with Convolutions (GoogLeNet/Inception), CVPR 2015. https://arxiv.org/abs/1409.4842
13. Szegedy et al., Rethinking the Inception Architecture for Computer Vision, CVPR 2016. https://arxiv.org/abs/1512.00567
14. Hu et al., Squeeze-and-Excitation Networks, CVPR 2018. https://arxiv.org/abs/1709.01507
15. Li et al., Selective Kernel Networks, CVPR 2019. https://arxiv.org/abs/1903.06586
16. Wang et al., CARAFE: Content-Aware ReAssembly of FEatures, ICCV 2019. https://arxiv.org/abs/1905.02188
17. Su et al., Pixel-Adaptive Convolutional Neural Networks (PAC), CVPR 2019. https://arxiv.org/abs/1904.05373
18. Vasu et al., MobileOne: An Improved One millisecond Mobile Backbone, CVPR 2023. https://arxiv.org/abs/2206.04040
19. Brock et al., High-Performance Large-Scale Image Recognition Without Normalization (NFNets), ICML 2021. https://arxiv.org/abs/2102.06171
20. Bachlechner et al., ReZero is All You Need: Fast Convergence at Large Depth, UAI 2021. https://arxiv.org/abs/2003.04887
21. Wu & He, Group Normalization, ECCV 2018. https://arxiv.org/abs/1803.08494
22. Ba, Kiros & Hinton, Layer Normalization, 2016. https://arxiv.org/abs/1607.06450
23. Zhang & Sennrich, Root Mean Square Layer Normalization, NeurIPS 2019. https://arxiv.org/abs/1910.07467
24. Wang et al., DeepNet: Scaling Transformers to 1,000 Layers, 2022. https://arxiv.org/abs/2203.00555
25. Bello, LambdaNetworks: Modeling Long-Range Interactions Without Attention, ICLR 2021. https://arxiv.org/abs/2102.08602
26. Liu et al., Pay Attention to MLPs (gMLP), NeurIPS 2021. https://arxiv.org/abs/2105.08050
27. Zamir et al., Restormer: Efficient Transformer for High-Resolution Image Restoration, CVPR 2022. https://arxiv.org/abs/2111.09881
28. Yang et al., Focal Modulation Networks (FocalNet), NeurIPS 2022. https://arxiv.org/abs/2203.11926
29. Rao et al., HorNet: Efficient High-Order Spatial Interactions with Recursive Gated Convolutions, NeurIPS 2022. https://arxiv.org/abs/2207.14284
30. Li et al., MogaNet: Multi-order Gated Aggregation Network, ICLR 2024. https://arxiv.org/abs/2211.03295
31. De Brabandere et al., Dynamic Filter Networks, NeurIPS 2016. https://arxiv.org/abs/1605.09673
32. Chen et al., Dynamic Convolution: Attention over Convolution Kernels, CVPR 2020. https://arxiv.org/abs/1912.03458
33. Zhu et al., Deformable ConvNets v2: More Deformable, Better Results, CVPR 2019. https://arxiv.org/abs/1811.11168
34. Schlag, Irie & Schmidhuber, Linear Transformers Are Secretly Fast Weight Programmers, ICML 2021. https://arxiv.org/abs/2102.11174
35. Ha, Dai & Le, HyperNetworks, ICLR 2017. https://arxiv.org/abs/1609.09106
36. Tay et al., Synthesizer: Rethinking Self-Attention in Transformer Models, ICML 2021. https://arxiv.org/abs/2005.00743
37. Tolstikhin et al., MLP-Mixer: An all-MLP Architecture for Vision, NeurIPS 2021. https://arxiv.org/abs/2105.01601
38. Radosavovic et al., Designing Network Design Spaces (RegNet), CVPR 2020. https://arxiv.org/abs/2003.13678
39. Tan & Le, EfficientNetV2: Smaller Models and Faster Training, ICML 2021. https://arxiv.org/abs/2104.00298
40. Ding et al., RepVGG: Making VGG-style ConvNets Great Again, CVPR 2021. https://arxiv.org/abs/2101.03697
41. Yu & Koltun, Multi-Scale Context Aggregation by Dilated Convolutions, ICLR 2016. https://arxiv.org/abs/1511.07122
42. Zbontar et al., Barlow Twins: Self-Supervised Learning via Redundancy Reduction, ICML 2021. https://arxiv.org/abs/2103.03230
43. Bardes, Ponce & LeCun, VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning, ICLR 2022. https://arxiv.org/abs/2105.04906
44. Huang et al., Decorrelated Batch Normalization, CVPR 2018. https://arxiv.org/abs/1804.08450
45. Rao et al., Global Filter Networks for Image Classification (GFNet), NeurIPS 2021. https://arxiv.org/abs/2107.00645
46. Hendrycks & Gimpel, Gaussian Error Linear Units (GELUs), 2016. https://arxiv.org/abs/1606.08415
