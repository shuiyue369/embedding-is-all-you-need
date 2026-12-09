# Training a per-token dynamic-convolution "memory module": literature review and remediation plan

**Scope.** A transformer layer whose FFN is replaced by a two-stage *per-token dynamic convolution*:
each token supplies a 28x28 code \`A\` that acts as a 28x28 kernel over a learned static image \`M1\` (316x316, 6 channels, stride 4) -> \`F\` (73x73), \`H0 = GELU(F)\`, \`H = H0 + MLP(H0)\` (1x1 conv 6->24->6, zero-init), then \`H\` acts as a 73x73 kernel over \`M2\` (316x316, stride 9) -> 28x28 per channel; channels are summed, divided by sqrt(6), and written back as \`x = x + eta * gamma * R\` with **no normalization on R**.

All URLs below were fetched and read unless explicitly marked **[UNVERIFIED]**.

---

## 0. Executive summary: the measured symptoms are one mechanism, not four

The single most important result of this review is that your layer-0 number is *quantitatively predicted* by the absence of normalization, and that the other three symptoms are downstream of the compensating \`gamma\`.

**Derivation (my analysis, not from a paper).** One output element of scan 1 is a sum of 28x28 = 784 products; one output element of scan 2 is a sum of 9x9 = 81 products. If \`A\` is LayerNorm'd (unit variance) and \`M1\`, \`M2\` are i.i.d. with unit variance, then

- \`std(F) = sqrt(784) * sigma_A * sigma_M1 = 28\`
- \`std(H0) = std(GELU(F)) ~= 0.58 * std(F) ~= 16\` (for a zero-mean Gaussian input, \`std(GELU)\` is ~0.58x the input std)
- \`std(Y) = sqrt(81) * std(H) * sigma_M2 = 9 * 16 = 146\`
- \`std(R) = std(Y)\` after the \`1/sqrt(6)\` sum normalization (independent channels)

so the predicted branch-to-residual ratio is \`0.58 * sqrt(784*81) = 0.58 * 252 ~= 146\`. **You measured 162.** The agreement is close enough that the conclusion is hard to escape: *the branch is not misbehaving; it is doing exactly what an unnormalized double sum of 63,504 terms must do.* Nothing pathological (dead units, bad init, adversarial data) is required to produce 162.

Everything else follows:

| Symptom | Mechanism |
|---|---|
| \`||R||/||u|| = 162\` at L0 | sqrt(784*81) gain, unnormalized. Expected, not a bug. |
| \`gamma\` had to shrink to 0.027 | \`eta*gamma*162 ~= 3.9\` => \`gamma ~= 4/162\`. Exactly the compensation you observe. |
| M1/M2 gradients are 5.3% + 3.9% of squared grad norm, spectra stay random | Every gradient to \`M1\`/\`M2\` is multiplied by \`eta*gamma/sqrt(6) ~= 0.01\`, i.e. **~146x below nominal**. 300M tokens at 1/146 of the effective learning rate is ~2M effective tokens. The spectra are random *because the branch is starved*, not because the parameterization is wrong. |
| 6-channel cancellation ratio 0.013 (vs 0.41 for independent) | A 77x cancellation. See §6: it is most likely a **DC** phenomenon (a large token-shared component with opposite signs per channel), not a sign of channels "fighting". |
| 48.5% token-shared energy at L0 | Residual-stream bias component ([massive activations](https://arxiv.org/abs/2402.17762): "their values largely stay constant regardless of the input, and they function as indispensable bias terms") **plus** GELU's positive mean (\`E[GELU(N(0,1))] = 1/(2*sqrt(pi)) ~= 0.28\`), which injects a token-independent DC into \`H\` even when \`F\` is zero-mean. |
| lr 1e-3 plateau, 2e-4 immediately -0.17 nats | Adam is scale-free: with \`gamma = 0.027\`, \`lr = 1e-3\` moves the gate by 3.7% of its own value per step, from a gradient that is 146x amplified. See §5. |

**Design implication.** Do not spend more effort tuning \`gamma\`. Change the parameterization so that \`||R||/||u||\` is O(1) *by construction*; then \`gamma ~ 0.1-1\` is meaningful, M1/M2 get O(1) gradients, and lr 1e-3 becomes usable again. The techniques for doing this are well established in the dynamic-filter literature (§1) and the deep-transformer stability literature (§4).

---

## 1. Q1: per-sample / per-token dynamic convolution kernels — how they control scale

This is the most directly relevant body of work, and it is remarkably consistent: **every method that predicts kernels and works at scale normalizes the kernel, bounds it, or divides by fan-in. The ones that do not, stay in regimes with small kernels or short horizons.**

| Method | Kernel normalization | Output scaling | Other stabilizers |
|---|---|---|---|
| [Dynamic Filter Networks](https://arxiv.org/abs/1605.09673) (Jia et al. 2016) | none by default; optional softmax to force "spiked" filters; optional separable factorization into horizontal/vertical 1D filters | none | operates on small filters / short-horizon video prediction; explicitly notes filters "can be sent through a softmax layer" when the task allows it |
| [Pixel-Adaptive Convolution](https://arxiv.org/abs/1904.05373) (Su et al. 2019) | **kernel is a fixed bounded functional form** (Gaussian/Laplacian of feature distance) multiplied elementwise with the static filter — never freely predicted | none needed: each weight is in [0,1] | adapting kernel has a closed form; only a scale/shape parameter is learned |
| [CARAFE](https://arxiv.org/abs/1905.02188) (Wang et al. 2019) | **softmax over the kernel**, so "the sum of kernel values [is] 1" | none needed | quote: *"The normalization step forces the sum of kernel values to 1, which is a soft selection across a local region. Due to the kernel normalizer, CARAFE does not perform any rescaling and change the mean values of the feature map"* |
| [CondConv](https://arxiv.org/abs/1904.04971) (Yang et al. 2019) | **no** — routing weights are \`sigmoid(FC(GAP(x)))\`, so each is in (0,1) but they do **not** sum to 1 | none | global average pooling of the input for routing (global context) |
| [DynamicConv](https://arxiv.org/abs/1912.03458) (Chen et al. 2020) | **softmax with a sum-to-one constraint**, explicitly to keep the aggregated kernel "within the convex hull" of the experts; *"The sum-to-one constraint further compresses the kernel space... It compresses the red line that comes from the origin into a dot by normalizing the attention sum"* | none needed (convex combination cannot exceed the largest expert) | **large softmax temperature** to flatten attention early: *"flattening attention (near-uniform) in early training epochs to facilitate the learning of convolution kernels"* |
| [Deformable Conv v2](https://arxiv.org/abs/1811.11168) (Zhu et al. 2018) | sampling weights are **bilinear** (partition of unity, sum to 1) | none needed | per-sample **modulation scalar passed through sigmoid** -> bounded in [0,1] |
| [Involution](https://arxiv.org/abs/2103.06255) (Li et al. 2021) | none; kernel generated per *position* by a 1x1-conv bottleneck with **BatchNorm + nonlinearity inside the generator** | none; output is \`sum_{KxK} kernel * x\` | kernel is *shared across channels within a group*, which caps the effective gain; BN after the operator |
| Hyper-convolutions / implicit kernels ([(2202.02701)](https://arxiv.org/abs/2202.02701)) | kernels emitted by a hypernetwork | none intrinsic | standard practice is to normalize inside the hypernetwork |
| [Synthesizer](https://arxiv.org/abs/2005.00743) (Tay et al. 2020) | per-token weight *matrices* (T x T) predicted from the token itself | — | shows random/synthetic alignment matrices are competitive — evidence that per-token weights carry signal even when not finely tuned |
| [Lambda layers](https://arxiv.org/abs/2102.08602) (Bello 2021) | per-token linear function; content part is a softmax over the local context (convex combination) | — | combines content lambda with a separately-parameterized positional lambda |
| [QK-norm / ViT-22B](https://arxiv.org/abs/2302.05442) (Dehghani et al. 2023) | **normalizes the two operands of a bilinear form** (L2-normalize q and k per head, learnable scale) | — | introduced specifically because "we observed divergent training loss after a few thousand steps" at ~8B params, traced to extreme attention-logit magnitudes |

**Answers to your specific sub-questions.**

- *Do they L2-normalize the kernel?* Yes — QK-norm is exactly L2 normalization of the operands of an inner product; PAC uses bounded kernels. Full L2 normalization (unit norm) is the right analogue for a *signed* feature-detecting filter, because it converts the inner product into a **normalized cross-correlation**, which is scale-free in \`A\` and bounded by \`||M1_patch||\`.
- *Softmax over the kernel?* CARAFE and DynamicConv do, and CARAFE states the benefit precisely: sum-to-1 preserves the mean and cannot rescale. The cost is that a softmax kernel is non-negative, i.e. a **low-pass averaging filter**. If \`M1\` is a learned image whose *structure* (edges, high frequencies) is the point, softmax destroys the signed selectivity you want. Softmax is the "safe mode"; zero-mean + L2 is the "expressive mode".
- *Scale outputs by 1/sqrt(fan-in)?* This is the standard conv/Glorot convention and it is *implicitly* what everybody relies on. It is necessary but not sufficient: it fixes the *typical* magnitude, not the *worst case*.
- *Per-branch normalization / bounded activations?* Yes — Deformable's sigmoid modulation, PAC's bounded kernel, gMLP's LayerNorm on the gate branch (see §4), NormFormer's post-branch LayerNorms (see §4).

**Key quantitative nuance (my analysis).** These normalizations are *not* equivalent:

| Kernel constraint | Bound on one output element | Gain vs unnormalized |
|---|---|---|
| none | \`sqrt(784) * sigma_A * sigma_M\` | 28x per scan |
| \`||K||_2 = 1\` | \`||M1_patch||_2 = sqrt(784) * sigma_M\` | 28x still (removes only \`sigma_A\`) |
| \`||K||_2 = 1\` **and** \`/sqrt(fan_in)\` | \`sigma_M\` (a correlation coefficient) | **1x** |
| softmax, sum-to-1, non-negative | \`max|M1_patch|\` | **1x** (and no mean shift) |
| \`||K||_1 = 1\` (signed) | \`max|M1_patch|\` | 1x |

So **L2 normalization alone does not fix your problem** — you must pair it with an explicit \`1/sqrt(fan_in)\` division, or use a sum-to-1 constraint. This is a common and expensive mistake.

---

## 2. Q2: video / image token representations — is a token ever a 2D map?

Short answer: **no mainstream video model makes a token carry a spatial map that is then used as a filter.** The field has converged on the opposite direction — flatten everything into a 1D vector per spatiotemporal patch and let attention do the mixing.

- [TimeSformer](https://arxiv.org/abs/2102.05095): each patch is a token; "divided space-time attention" factorizes attention rather than changing the token's shape.
- [ViViT](https://arxiv.org/abs/2103.15691): "extracts spatio-temporal tokens from the input video"; the model variants factorize the spatial and temporal dimensions to control sequence length. A tubelet is flattened into a vector immediately.
- [Video Swin](https://arxiv.org/abs/2106.13230): 3D shifted windows — locality is imposed by the *attention window*, never by a per-token kernel.
- [VideoMAE](https://arxiv.org/abs/2203.12602): "video tube masking" with ~90% masking ratio; again, tubelets are vectors.
- [V-JEPA](https://arxiv.org/abs/2404.08471) / [V-JEPA 2](https://arxiv.org/abs/2506.09985): feature prediction in latent space; tokens are latent patch embeddings.
- [Sora](https://openai.com/index/video-generation-models-as-world-simulators/): "a transformer architecture that operates on **spacetime patches** of video and image latent codes" — patches are compressed by a 3D VAE, then flattened.
- [VideoMamba](https://arxiv.org/abs/2403.06977): replaces attention with a linear-complexity SSM over a flattened token sequence.
- [DiT](https://arxiv.org/abs/2212.09748) and its video descendants: patchify -> token vectors.

**What does transfer from this literature:**

1. **Normalize immediately after the tokenizer.** Every one of these models applies a norm (LayerNorm/RMSNorm) right after patch embedding, because a linear patch projection with fan-in \`p^2*C\` has exactly the fan-in gain problem you have. Your \`A\` is LayerNorm'd (good) but \`H\` is not re-normalized before scan 2 (bad).
2. **Factorized normalization.** Video models that keep a spatial axis (ViViT's factorized variants, Video Swin) normalize per token, not globally. In your case the analogue is: normalize \`H\` per channel, per token, spatially — i.e. an RMSNorm over the 73x73 map — rather than a batch statistic.
3. **adaLN-Zero as branch gating** ([DiT](https://arxiv.org/abs/2212.09748)): *"we also regress dimension-wise scaling parameters gamma that are applied immediately prior to any residual connections... We initialize the MLP to output the zero-vector... this initializes the full DiT block as the identity function."* This is the diffusion-transformer answer to "branch output norm control", and it is the direct precedent for your \`eta * gamma\`.

**Honest assessment:** your architecture has no close precedent. The nearest relatives are dynamic filters (§1) and hypernetworks, not video transformers. That is a research opportunity but it also means you cannot rely on "what video models do" for guidance; the stability lessons must come from §1 and §4.

---

## 3. Q3: convolution as matmul with per-sample weights — numerics

**The implementation fact.** Convolution has been implemented as GEMM (im2col + BLAS) since [cuDNN](https://arxiv.org/abs/1410.0759) (Chetlur et al. 2014). Your scan is the *batched, per-sample-filter* case: a grouped convolution with \`groups = B*C\`, weight shape \`(B*C, 1, 28, 28)\`, input reshaped to \`(1, B*C, 316, 316)\`. Do **not** materialize im2col here: \`unfold(M1)\` for one channel is \`316*316*784\` floats ~= 78M ~= 313 MB fp32, x6 channels x batch — infeasible. The grouped-conv trick keeps it in cuDNN.

**The numerical fact.** A dot product of \`n\` terms computed in precision \`eps\` has relative error bounded by \`n * eps * (sum|x_i y_i| / |sum x_i y_i|)\`; with random rounding the error grows like \`sqrt(n) * eps * kappa\`, where \`kappa\` is the cancellation ratio \`sum|x_i y_i| / |sum x_i y_i|\`.

Your measured channel-cancellation ratio is \`||sum_c Y_c|| / sum_c ||Y_c|| = 0.011-0.016\`, i.e. **\`kappa ~= 60-90\`**. Combine that with \`n = 784\`:

| Precision | \`eps\` | \`sqrt(784) * eps * kappa\` (kappa=77) | Verdict |
|---|---|---|---|
| FP32 | 6e-8 | \`28 * 6e-8 * 77 = 1.3e-4\` | fine |
| TF32 (10-bit mantissa) | 4.9e-4 | \`28 * 4.9e-4 * 77 = 1.06\` | **100% error — the conv output is noise** |
| BF16 (8-bit mantissa) | 3.9e-3 | \`28 * 3.9e-3 * 77 = 8.4\` | meaningless |
| FP16 | 4.9e-4 | same as TF32 | 100% error |

Consequences you should act on immediately:

1. **The 6-way channel sum must be done in FP32.** Six terms at \`eps_bf16\` with \`kappa=77\` gives \`6 * 3.9e-3 * 77 ~= 1.8\` — you are summing six large numbers to get a small one in a format with ~2.4 decimal digits. Cast \`Y\` to fp32, sum, then cast back.
2. **Disable TF32 for the scan convolutions.** PyTorch enables TF32 for **convolutions** by default (\`torch.backends.cudnn.allow_tf32 = True\`), while matmul TF32 has been off by default since 1.12. If you are on Ampere or newer and have not touched this flag, your 784-term dots are computed at 10-bit mantissa. **[Verify in your build]** — I could not render the PyTorch numerics note (the page is JS-rendered); the flag semantics are documented at <https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html>.
3. **Do not enable reduced-precision reduction.** PyTorch's \`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction\` / \`allow_fp16_reduced_precision_reduction\` default to True, which accumulates the K dimension of a GEMM in the low-precision type. For a 784-long K with \`kappa=77\` this is fatal. See the same PyTorch note.
4. **Mixed-precision best practice is FP32 accumulation of reductions**, per [Micikevicius et al. 2017](https://arxiv.org/abs/1710.03740) ("we recommend maintaining a single-precision copy of the weights... FP32 accumulation") and the [BFLOAT16 study](https://arxiv.org/abs/1905.12322).
5. **Kahan / pairwise summation** ([Kahan 1965](https://en.wikipedia.org/wiki/Kahan_summation_algorithm)) is only worth it if you cannot use FP32. Pairwise (tree) reduction reduces the error from \`n*eps\` to \`log2(n)*eps\` and is free in most reductions; \`numpy.sum\` already uses pairwise summation. For \`n=784\` in FP32 you do not need Kahan.
6. **Structural lesson.** A 77x cancellation means you are spending ~2.5 decimal digits of your dynamic range to represent the answer. FP32 has ~7.2 digits, so you survive — but this is a *design smell*. The fix is to remove the need for cancellation (see §6), not to add precision.

---

## 4. Q4: stability techniques mapped onto your symptoms

### 4a. DC removal / zero-mean before a large linear map
- LayerNorm itself is the canonical instance: it re-centers and re-scales ([Ba et al. 2016](https://arxiv.org/abs/1607.06450)). Your \`A\` is LayerNorm'd, so \`A\` has zero mean **across the 784 channels of one token** — but that is *not* the same as zero mean **across tokens**. A token-independent vector survives LayerNorm untouched.
- [Massive activations](https://arxiv.org/abs/2402.17762) (Sun et al. 2024) documents that a handful of activations are ~1e5x larger than the rest, "largely stay constant regardless of the input", and "function as indispensable bias terms". That is precisely a token-shared DC that LayerNorm cannot remove.
- **Signal-processing fact:** a kernel with \`sum(K) = 0\` has exactly zero DC gain; a kernel with \`sum(K) = 1\` has unit DC gain. A kernel with \`sum(K) = 784\` amplifies the DC by 784. With no constraint on \`sum(A)\`, the DC gain of scan 1 is a free parameter of order \`sqrt(784)\` — and it is the largest single term in the sum.

### 4b. Weight standardization / spectral normalization on large static matrices
- [Weight Standardization](https://arxiv.org/abs/1903.10520) (Qiao et al. 2019): \`W_hat = (W - mean_row(W)) / std_row(W)\`, then apply the usual affine. It brings BN's two benefits (smoother loss landscape, avoidance of "elimination singularities") to the weights themselves; adopted in [ConvNeXt](https://arxiv.org/abs/2201.03545).
- [Spectral normalization](https://arxiv.org/abs/1802.05957) (Miyato et al. 2018): divide by the top singular value so \`||W||_2 = 1\`. Directly bounds \`||F||_2 <= ||M1||_2 * ||K||_2\`.
- Your "effective rank 97-99% of random" observation is an argument *for* these: a 316x316 matrix that is being used as a filter bank does not need to be low-rank, but it does need controlled conditioning.

### 4c. Scaled residual branches
- [LayerScale / CaiT](https://arxiv.org/abs/2103.17239) (Touvron et al. 2021): a **per-channel learnable scale** on the residual branch, initialized to a small constant (1e-6 in their deep regime, 1e-4 in the shallow one **[UNVERIFIED — math was stripped from the HTML I could read; the mechanism is stated in the paper, the exact constants are from memory]**). This is exactly your \`gamma\`, except per-channel and per-branch, and it is applied *before* the add.
- [ReZero](https://arxiv.org/abs/2003.04887) (Bachlechner et al. 2020): "gating each residual connection using a **single zero-initialized parameter**", which "satisfies initial dynamical isometry". Your \`gamma = 0.1\` init is ReZero-like; the problem is not the init, it is that the branch magnitude is 162x too large for the gate to have authority.
- [DeepNorm / DeepNet](https://arxiv.org/abs/2203.00555) (Wang et al. 2022): *"DeepNorm up-scales the residual connection before performing layer normalization. Besides, we down-scale the parameters during initialization... we only scale the weights of feed-forward networks, as well as the value projection and the output projection of attention layers."* The depth-dependent \`alpha\`, \`beta\` are the canonical "residual scaling by depth" recipe **[exact exponents alpha=(2N)^{1/4}, beta=(8N)^{-1/4} UNVERIFIED — math stripped]**.

### 4d. Output normalization of a branch (RMSNorm before the residual add)
This is the technique that most directly matches your "NO normalization on R".
- [NormFormer](https://arxiv.org/abs/2110.09456) (Shleifer et al. 2021) does exactly this: *"we apply head-wise scaling inside the attention module and add two additional LayerNorm operations: one after the attention module and a second after the first fully connected layer"* — i.e. **a LayerNorm on the branch output, immediately before the residual add**, plus a scaled initial residual.
- [CogView](https://arxiv.org/abs/2105.13290) (Ding et al. 2021) introduced "Sandwich-LN" for exactly the overflow/divergence you would expect from large branch outputs: *"In the deep layers, the values of the outputs could explode to be as large as [1e4], making the variation in LayerNorm overflow"*, solved with PB-Relax (divide by the max) and Sandwich-LN.
- [RMSNorm](https://arxiv.org/abs/1910.07467) (Zhang & Sennrich 2019) is the cheap version (no mean subtraction, no bias) and is what I would use on \`R\`.
- **Trade-off:** normalizing \`R\` destroys its magnitude information, so \`eta\`/\`gamma\` become the *only* magnitude knob (which is what you want — it makes the write strength a well-conditioned scalar rather than a 162x random variable). The cost is one extra reduction per token per layer and the loss of any "confidence" signal encoded in \`||R||\`. In practice every large model that does this (NormFormer, CogView, DiT's adaLN-Zero) reports it as a win.

### 4e. muP / maximal-update parameterization for large fan-in sums
- [Tensor Programs V / μP](https://arxiv.org/abs/2203.03466) (Yang et al. 2022): the maximal-update parameterization assigns **a different initialization variance and a different learning-rate multiplier to each parameter tensor**, chosen so that the optimal hyperparameters are invariant to width. The relevant consequence for you: a single global LR is *provably* the wrong thing when tensors have fan-ins spanning 784 (embedding-adjacent), 63,504 (the effective branch), and 316x316 (M1/M2).
- μP's "spectral condition" (output matrices should have bounded spectral norm, i.e. be initialized at \`1/sqrt(fan_in)\` and tracked) is the principled version of "weight standardization on M1/M2".

### 4f. QK-norm style tricks
- [ViT-22B](https://arxiv.org/abs/2302.05442): QK normalization was added because of divergent loss at ~8B parameters caused by extreme attention-logit magnitudes. [QKNorm](https://arxiv.org/abs/2010.04245) (Henry et al. 2020): *"apply l2 normalization along the head dimension of each query and key matrix prior to multiplying them and then scale up by a learnable parameter instead of dividing by the square root of the embedding dimension."*
- **Why it transfers:** your scan is a bilinear form \`<A, M1_patch>\` exactly as attention is \`<q, k>\`. QK-norm is the precedent for "normalize both operands of a learned bilinear form". Your case is *worse* than attention because the fan-in is 784 rather than \`d_head\`, and because \`A\` is unbounded in norm.

### 4g. Branch output norm control in diffusion / video transformers
- [DiT adaLN-Zero](https://arxiv.org/abs/2212.09748): regress a dimension-wise \`gamma\` applied immediately before each residual connection, initialize the regressor to output zero -> the block starts as identity. This is the cleanest existing answer to "how do I let the network choose its own branch gain without letting it explode": start at exactly zero, and let the gate grow only as fast as it earns.
- [CogView](https://arxiv.org/abs/2105.13290) Sandwich-LN as above.
- **[UNVERIFIED]** I intended to cite Stable Diffusion 3's QK-norm/RMSNorm usage as a second video/diffusion example; the arXiv HTML page timed out repeatedly and I could not confirm the exact sentences, so I am not asserting it.

### 4h. Channel-sum / multi-branch interference (this is Q6, placed here for the mapping)
See §6.

---

## 5. Q5: why lr 1e-3 plateaued and 2e-4 kept improving

Three independent, mutually reinforcing explanations. All three predict the *immediate* (not gradual) 0.17-nat improvement you saw.

1. **Adam is scale-free, so a tiny parameter with a huge upstream gain is destroyed at high LR.** Adam's update magnitude is ~\`lr\` per element regardless of gradient scale. With \`gamma = 0.027\` and \`lr = 1e-3\`, each step moves the gate by up to 3.7% of its own value, driven by a gradient that has been multiplied by 162 through the branch. The gate is not learning, it is performing a random walk with 3.7% steps. At \`lr = 2e-4\` the step is 0.74% and the parameter can actually integrate signal. The same argument applies to \`eta\`.
2. **Edge of stability.** [Cohen et al. 2021](https://arxiv.org/abs/2103.00065): full-batch GD "typically operates in a regime we call the Edge of Stability... the maximum eigenvalue of the training loss Hessian hovers just above the numerical value 2/(step size), and the training loss behaves non-monotonically over short timescales". The Hessian curvature contributed by the memory branch scales like \`(dR/dtheta)^2 ~ 162^2\` relative to a normalized branch, so the maximum stable LR for the branch is ~4 orders of magnitude below that of the rest of the network. A single global LR must therefore be set by the *sharpest* direction — which is your branch. This is the single best explanation for "lr 1e-3 plateaus, 2e-4 immediately better": you are LR-limited by the worst-conditioned sub-network, and the fix is to condition it, not to keep lowering the global LR.
3. **Adaptive-optimizer variance in early training.** [Liu et al. 2019](https://arxiv.org/abs/1908.03265) show that the adaptive learning rate has large variance early in training (the \`1/sqrt(v)\` denominator is computed from few/noisy samples), motivating RAdam and longer warmup. With six highly-cancelling channels, the gradient variance is far above what the usual \`beta2 = 0.999\` / \`eps = 1e-8\` defaults were tuned for.

**Concrete guidance for large-magnitude branches:**

| Knob | Recommendation | Why |
|---|---|---|
| Global LR | do not lower it as the *fix*; lower it as a *symptom treatment* while you fix the parameterization | §5.2: the branch sets the stability limit |
| Per-tensor LR | **required**. Separate groups for embeddings (down), gates (down ~10x), M1/M2 (up ~10-100x), attention (unchanged) | [μP](https://arxiv.org/abs/2203.03466); [LARS](https://arxiv.org/abs/1708.03888) and [LAMB](https://arxiv.org/abs/1904.00962) implement layer-wise trust ratios for exactly this reason |
| Gradient clipping | replace global-norm clipping with **unit-wise adaptive clipping**: clip \`||grad_W|| / ||W||\` per tensor | [NFNets / AGC](https://arxiv.org/abs/2102.06171): "we develop an adaptive gradient clipping technique which overcomes these instabilities... [NF models] are often unstable for large learning rates". Your global clip at 1.0 with a pre-clip norm of 4.28 lets the embedding (44.5%) and gates (32.1%) dominate the clip budget while M1/M2 (9.2%) are scaled by the same factor — AGC gives each tensor its own budget |
| Clipping frequency | once per optimizer step, after unscaling, on the *summed* gradient | standard; PaLM-style |
| \`beta2\` | 0.95 (not 0.999) if the branch gradients are heavy-tailed/noisy | shorter memory for a non-stationary second moment |
| \`eps\` | 1e-6 to 1e-8, but **relative** to the parameter's own scale; if you adopt per-tensor LR, eps must not swallow the small-LR groups | [Liu et al. 2019](https://arxiv.org/abs/1908.03265) |
| Warmup | 2-5% of steps, or a "zero-init + slow gate growth" scheme (adaLN-Zero) | gates should not be asked to find their value in the first 100 steps |

**Direct answer to "why did 2e-4 keep improving?"** Because at 2e-4 the gate parameters stopped random-walking and the branch became a *learnable* rather than *noise-injecting* component. You did not find a better optimum; you found the stability threshold. Once \`||R||/||u||\` is O(1) by construction, that threshold moves up by ~2 orders of magnitude and 1e-3 (or higher) should become usable.

---

## 6. Q6: avoiding destructive interference across the 6 channels

First, a diagnostic that determines which of the two very different fixes you need.

**Hypothesis (mine, testable in ~20 lines):** the cancellation is a **DC phenomenon**. If \`H\` is dominated by a token-shared component \`H_bar\` (48.5% of energy at L0, per your own measurement), then \`Y_c ~= <H_bar, M2_c>\` and \`sum_c Y_c ~= <H_bar, sum_c M2_c>\`. A cancellation ratio of 0.013 then means \`||sum_c M2_c|| / sum_c ||M2_c|| ~= 0.013\` — the optimizer has learned *anti-correlated DC gains* across channels in order to keep the write small, which is exactly what it must do when \`gamma\` is pinned at 0.027.

**Diagnostic:** recompute \`||sum_c Y_c|| / sum_c ||Y_c||\` after (a) subtracting the per-channel spatial mean of \`H\` (high-pass), and (b) subtracting the token-mean of \`H\` (batch average). Also report \`sum_c sum_{uv} M2_c[uv]\` directly. If the ratio returns to ~0.4 under (a) or (b), the channels are not fighting — the DC is. That single measurement decides the next 2 weeks of work.

**Techniques, in order of directness:**

1. **Normalize before summing** (per-channel RMSNorm on \`Y_c\`, then a learnable per-channel scale). This removes the *incentive* to cancel: cancellation is a magnitude-control strategy, and if magnitude is controlled elsewhere the strategy is no longer useful. Precedent: [NormFormer](https://arxiv.org/abs/2110.09456), [CogView](https://arxiv.org/abs/2105.13290) Sandwich-LN.
2. **Convex-combination gating instead of a plain sum** — softmax over the 6 channels with sum-to-1 ([DynamicConv](https://arxiv.org/abs/1912.03458) insight #1: the sum-to-one constraint "compresses the red line that comes from the origin into a dot by normalizing the attention sum"; [CondConv](https://arxiv.org/abs/1904.04971) shows the *un*normalized version, sigmoid gates, which does not have this guarantee). A convex combination **cannot exceed the largest channel** — the "cancellation ratio" is then bounded below by \`1/sqrt(6)\` automatically and the degenerate solution is unreachable.
3. **Large softmax temperature early** ([DynamicConv](https://arxiv.org/abs/1912.03458)): near-uniform gates at init so all six channels get gradient, then sharpen. This is the multi-branch analogue of warmup and it directly prevents "one channel wins, five are noise".
4. **Load-balancing / entropy regularizer on the gates** ([Switch Transformer](https://arxiv.org/abs/2101.03961) uses an auxiliary load-balance loss and reports that MoE training is unstable without such care). Your 6 channels are a 6-expert MoE with a sum aggregator; the MoE literature's failure modes (expert collapse, router noise) are the same.
5. **Concatenate instead of sum.** \`R = W_out [Y_1; ...; Y_6]\` with \`W_out\` zero-init. This makes interference *impossible* (no shared sum) at the cost of 6x the output width into one 784-d projection. Precedent: [Inception](https://arxiv.org/abs/1409.4842) concatenates branches for exactly this reason; [ResNeXt](https://arxiv.org/abs/1611.05431) is the grouped-conv version.
6. **Decorrelation, if cancellation persists after 1-3.** [Decorrelated Batch Normalization](https://arxiv.org/abs/1804.08450) (Huang et al. 2018) whitens activations (ZCA, explicitly preferred over PCA because PCA causes "stochastic axis swapping"). Applied across the 6 channel outputs, whitening forces \`||sum_c Y_c|| = sqrt(6) ||Y_c||\` — the exact opposite of your 0.013. An orthogonality penalty on the channel outputs is the cheap approximation.
7. **Per-channel learnable scales** ([LayerScale](https://arxiv.org/abs/2103.17239)) so a channel can be turned *down* without being turned *negative*. Cancellation is what happens when a channel's only way to reduce its contribution is to invert.

---

## 7. Ranked techniques (expected value for your failure modes)

Ranking is by expected value against **magnitude explosion (M) / channel cancellation (C) / high-LR instability (L) / random-like spectra (S)**. Complexity: Lo = <1 day, Mid = 1-3 days, Hi = >1 week incl. re-tuning.

| # | Technique | What it is | Why it helps *your* symptoms | Cx | EV | Citation |
|---|---|---|---|---|---|---|
| 1 | **Normalize both kernels** — \`K <- K - mean(K)\`, \`K <- K / ||K||_2\`, then \`F <- F / sqrt(fan_in)\` (28 for scan 1, 9 for scan 2); OR softmax over the 28x28 kernel | kernel becomes a normalized cross-correlation / convex weights | Removes the \`sqrt(784*81)=252\` gain in one line. M: kills 162 -> O(1). S: restores M1/M2 gradient by ~146x. L: moves the stability threshold up ~2 orders. C: removes the need to cancel. | Lo | **Highest** | [CARAFE](https://arxiv.org/abs/1905.02188), [PAC](https://arxiv.org/abs/1904.05373), [QK-norm](https://arxiv.org/abs/2302.05442) |
| 2 | **RMSNorm on R** before the write; delete \`eta\`/\`gamma\`, replace with one learnable per-channel scale init 0.1 | branch output normalized, magnitude becomes a scalar knob | M: write strength becomes a controlled scalar instead of a 162x random variable; kills the 1/162 compensation. L: removes the sharpest curvature direction. S: un-starves M1/M2. | Lo | **Very high** | [NormFormer](https://arxiv.org/abs/2110.09456), [CogView](https://arxiv.org/abs/2105.13290), [RMSNorm](https://arxiv.org/abs/1910.07467) |
| 3 | **DC removal on A and H** — subtract the token-mean code, and the per-channel spatial mean of \`H\`; equivalently constrain \`sum(M1)=0\` | annihilate the token-shared component before it is convolved | C: if the cancellation is DC (very likely), this is the fix. M: removes the largest single term. S: lets M1/M2 learn structure instead of a bias. | Lo | **Very high** | [Massive activations](https://arxiv.org/abs/2402.17762), [LayerNorm](https://arxiv.org/abs/1607.06450) |
| 4 | **FP32 accumulation + disable TF32 for the scans and the channel sum** | numerics | C: with \`kappa=77\` and 784 terms, TF32 gives ~100% error — your R *and its gradient* may be largely rounding noise. | Lo | **Very high (correctness)** | [cuDNN](https://arxiv.org/abs/1410.0759), [Micikevicius 2017](https://arxiv.org/abs/1710.03740), [bf16 study](https://arxiv.org/abs/1905.12322), [PyTorch note](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) |
| 5 | **Per-tensor LR groups (μP-style)** — M1/M2 x10-100, gates x0.1, embedding x0.3 | per-parameter learning rates | S: directly addresses "M1/M2 at 1/146 effective LR". L: lets the global LR be set by the well-conditioned part. | Lo | High | [μP](https://arxiv.org/abs/2203.03466), [LARS](https://arxiv.org/abs/1708.03888), [LAMB](https://arxiv.org/abs/1904.00962) |
| 6 | **Softmax (sum-to-1) gating over the 6 channels** with large temperature at init | convex combination of channels | C: makes 0.013 unreachable by construction; bounds \`||R||\` by the largest channel. L: near-uniform init = all channels get gradient. | Lo | High | [DynamicConv](https://arxiv.org/abs/1912.03458), [Switch Transformer](https://arxiv.org/abs/2101.03961) |
| 7 | **Weight standardization on M1/M2** | \`W <- (W - mean)/std\` per row | S: keeps conditioning bounded, prevents a few rows dominating. M: makes \`||F||\` predictable. | Lo | Medium-high | [Weight Standardization](https://arxiv.org/abs/1903.10520), [ConvNeXt](https://arxiv.org/abs/2201.03545) |
| 8 | **Spectral normalization (sigma) on M1/M2** | divide by top singular value | M: hard bound \`||F||_2 <= ||M1||_2 * ||K||_2\`. S: forces non-random conditioning. | Mid | Medium-high | [Spectral norm](https://arxiv.org/abs/1802.05957) |
| 9 | **Unit-wise adaptive gradient clipping (AGC)** instead of global-norm clip | clip by \`||grad||/||W||\` per tensor, lambda ~ 0.01-0.04 | L: your clip budget is currently consumed by embedding (44.5%) + gates (32.1%); AGC gives M1/M2 their own budget. | Lo | Medium-high | [NFNets](https://arxiv.org/abs/2102.06171) |
| 10 | **Lower LR + longer warmup + \`beta2=0.95\`, tuned eps** (interim only) | optimizer hygiene | L: buys stability while 1-4 land. | Lo | Medium (bridge) | [RAdam/variance](https://arxiv.org/abs/1908.03265), [edge of stability](https://arxiv.org/abs/2103.00065) |
| 11 | **Per-channel RMSNorm on Y_c + learnable per-channel scale** | normalize each branch before summing | C: removes the incentive to cancel. M: bounds each channel. | Lo | Medium | [LayerScale](https://arxiv.org/abs/2103.17239), [NormFormer](https://arxiv.org/abs/2110.09456) |
| 12 | **Concatenate channels + zero-init projection** | replace sum with concat | C: interference becomes impossible. | Mid | Medium | [Inception](https://arxiv.org/abs/1409.4842), [ResNeXt](https://arxiv.org/abs/1611.05431) |
| 13 | **Measure heavy-tail exponent alpha (PL_Alpha_Hill) instead of effective rank** | diagnostic, not a fix | S: "97-99% of random" may be the wrong statistic; trained weight spectra develop power-law tails and the exponent correlates with quality. | Lo | Medium (diagnostic) | [Martin & Mahoney](https://arxiv.org/abs/1901.08276) |
| 14 | **adaLN-Zero-style gate** — predict \`gamma\` from the token, init the predictor to zero | self-gating branch | M/L: block starts as identity, gate grows only as fast as it earns. | Mid | Medium | [DiT](https://arxiv.org/abs/2212.09748) |
| 15 | **Decorrelation / whitening of channel outputs** | ZCA across channels | C: forces \`||sum||=sqrt(6)||Y||\`; only if 1-3 and 6 do not fix cancellation. | Mid | Low-medium | [Decorrelated BN](https://arxiv.org/abs/1804.08450) |
| 16 | **QK-norm on attention** | L2-normalize q,k per head | L: attention is only 13.2% of grad norm today, but a large residual makes logits explode. | Lo | Low-medium | [ViT-22B](https://arxiv.org/abs/2302.05442), [QKNorm](https://arxiv.org/abs/2010.04245) |
| 17 | **DeepNorm-style depth scaling** | up-scale residual, down-scale branch init by depth | L: only 4 layers, so the depth term is small; low priority for you. | Lo | Low | [DeepNet](https://arxiv.org/abs/2203.00555), [ReZero](https://arxiv.org/abs/2003.04887) |

---

## 8. What to try next, in order

**Phase 0 — 2 hours, zero risk, do first.**
1. \`torch.backends.cudnn.allow_tf32 = False\`; \`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False\`; cast \`Y\` to fp32 before the channel sum. Re-measure \`||sum_c Y_c|| / sum_c ||Y_c||\` and \`||R||/||u||\`. If either moves materially, everything downstream was being measured through a rounding-error lens.
2. Add the DC diagnostic from §6 (high-pass \`H\`, then recompute the cancellation ratio). **This one number chooses between technique #3 and technique #6.**

**Phase 1 — 1 day, the actual fix.**
3. Normalize both kernels (#1) and RMSNorm \`R\` (#2). Concretely:
   \`\`\`python
   # scan 1, per token, per channel:  A (B,6,28,28), M1 (6,316,316)
   K = A - A.mean(dim=(-2,-1), keepdim=True)                 # DC removal
   K = K / (K.flatten(2).norm(dim=2, keepdim=True).unsqueeze(-1) + 1e-6)
   F = F.conv2d(M1, weight=K.reshape(B*6,1,28,28), stride=4, groups=B*6) / 28.0
   H = F.gelu()
   H = H + mlp(H)                                            # zero-init 1x1
   H = H - H.mean(dim=(-2,-1), keepdim=True)                 # kill GELU's DC
   # scan 2
   K2 = H / (H.flatten(2).norm(dim=2, keepdim=True).unsqueeze(-1) + 1e-6)
   Y  = F.conv2d(M2, weight=K2.reshape(B*6,1,73,73), stride=9, groups=B*6) / 9.0
   Y  = Y.float()                                            # fp32 channel sum
   R  = (Y.sum(dim=1, keepdim=True) / 6**0.5).to(x.dtype)
   R  = R * torch.rsqrt(R.float().pow(2).mean(dim=(1,2,3), keepdim=True) + 1e-6)  # RMSNorm
   x  = x + gamma * R                                        # gamma per-channel, init 0.1
   \`\`\`
   Use \`groups=B*6\` — never materialize im2col here (313 MB per channel).
4. Remove \`eta\`; make \`gamma\` a per-channel learnable vector init 0.1. Keep the zero-init 1x1 MLP.

**Expected effect:** \`||R||/||u||\` 162 -> ~0.5-2 at every layer; M1/M2 share of squared grad norm from 9.2% to ~40-60%; the need for \`gamma=0.027\` disappears. **Falsifiable check:** if \`||R||/||u||\` does not drop by >10x, my §0 derivation is wrong and you should re-examine the actual kernel/stride indexing.

**Phase 2 — 1-2 days, optimizer.**
5. Per-tensor LR groups (#5) + AGC (#9). Then re-sweep LR: try 2e-4, 5e-4, 1e-3. **The prediction from §5 is that 1e-3 becomes usable and beats 2e-4.** If it does not, the sharpness is coming from somewhere else (likely attention or the embedding) and AGC will tell you which tensor is clipping.
6. \`beta2=0.95\`, warmup 2% of steps.

**Phase 3 — only if symptoms persist.**
7. Channel gating (#6) or concat (#12) — but only if the Phase-0 DC diagnostic said the cancellation is *not* DC.
8. Weight standardization (#7) then spectral norm (#8) on M1/M2.
9. Re-measure spectra with \`PL_Alpha_Hill\` (#13) rather than effective rank, and compare against a *matched* random baseline at the same depth/width — "97-99% of random" may be entirely normal for a 316x316 conv-like operator.

---

## 9. Explicitly unverified / caveats

- **[UNVERIFIED] Kernel Prediction Networks (Bako et al., CVPR 2017).** Not on arXiv; the CVF HTML page I tried 404s and PDFs are not fetchable in this environment. The frequently quoted claim that "kernel prediction converges faster with greater stability than direct prediction" reached me only through a secondary source (a patent citing it), so I do not cite it as established. The paper is *Kernel-Predicting Convolutional Networks for Denoising Monte Carlo Renderings*, ACM TOG 36(4), DOI 10.1145/3072959.3073702.
- **[UNVERIFIED] LayerScale exact init constants** (1e-6 deep / 1e-4 shallow) and **DeepNorm exact exponents** (\`alpha=(2N)^{1/4}\`, \`beta=(8N)^{-1/4}\`): the arXiv HTML renderings replace all math with placeholders, so I could verify the *mechanism* from the text but not the constants. The mechanisms are as stated; do not quote the constants without checking the PDFs.
- **[UNVERIFIED] gMLP's "LayerNorm on the gate branch".** I believe the Spatial Gating Unit normalizes \`Z\` with LayerNorm before the elementwise product, but I could not locate the sentence in the fetched HTML. [gMLP](https://arxiv.org/abs/2105.08050) is otherwise a good precedent for "normalize one operand of a multiplicative interaction".
- **[UNVERIFIED] SD3's QK-norm/RMSNorm.** The arXiv HTML page timed out on three attempts. I therefore cite [ViT-22B](https://arxiv.org/abs/2302.05442) and [DiT](https://arxiv.org/abs/2212.09748) as the diffusion/large-model norm-control precedents instead.
- **[UNVERIFIED] PyTorch TF32-for-conv default.** The PyTorch numerical-accuracy note is JS-rendered and returned 72 characters; the flag names and semantics are from my knowledge of the library. Verify with \`print(torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)\` on your build.
- **My own analysis, not literature:** the \`0.58 * sqrt(784*81) ~= 146\` prediction; the \`kappa ~= 77\` -> precision table; the claim that \`gamma = 4/162\`; the 146x gradient-starvation argument; the GELU-mean DC injection argument; the DC-dominance hypothesis for channel cancellation; the inference that \`lr=1e-3\` is above the branch's stability threshold. These are quantitative and falsifiable, and each has a stated check in §8. They are consistent with your measurements but they are *my* derivations.
- **Coverage gap:** I did not find any paper that trains a network where a *token's own 2D feature map* is used as a convolution kernel over a *learned image*. The dynamic-filter and video-token literatures are adjacent but neither contains your architecture. Claims of the form "X is standard practice for this architecture" would be false; the recommendations above are transfers, and I have flagged the mechanism in each case.
