# Conv-Compress Transformer (draft, no training)

## Block order

For each block at width d:

1. **Conv layer** on the current token's d-dim feature vector
   - kernel = 65, stride = 1, no padding
   - valid conv gives exactly d-64 features
   - GELU + Linear(d-64, d): the conv-side MLP transform back to d
2. **Standard causal multi-head attention** at width d
   - heads = d / 64, head_dim = 64
   - attends over the conv outputs of all tokens in this block
3. **Shrink MLP**
   - RMSNorm + Linear(d, d-64), one layer
   - output width becomes d-64

No residual can be added across the shrink (width changes); the conv and
attention residuals live inside width d.

## Width flow (8 blocks)

```text
1024 -> 960 -> 896 -> 832 -> 768 -> 704 -> 640 -> 576 -> 512
heads: 16, 15, 14, 13, 12, 11, 10, 9
head_dim: 64 everywhere
```

- E_in = [6400, 1024]
- E_out = [6400, 512]
- logits = [B, 1024, 6400]

## Stats

```text
params  = 40,783,624
MAC/seq = 48,844,505,088
```

## Conv width

kernel=65, stride=1, padding=0:

```text
output = d - 65 + 1 = d - 64
```

No cropping is used; one block always reduces the width by exactly 64.
