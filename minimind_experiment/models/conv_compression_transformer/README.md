# 卷积压缩 Transformer (Convolutional Compression Transformer, CCT)

状态：模型已写入，准备训练；旧模型不重跑。

## 结构

- 12 个 block：4 × 1024，4 × 512，4 × 256
- 每个 stage 结束后做一次主干压缩：1024→512，512→256，256→128
- 所有层固定 **16 个 head**
  - d=1024: head_dim=64
  - d=512: head_dim=32
  - d=256: head_dim=16
- 每个 block：
  1. 对 h 做因果多头注意力，取出 softmax 加权后的每头 V；
  2. 每个 head 一个独立 1D 卷积核，沿该 head 的 V 特征轴卷积（kernel=3, stride=1, padding=1，前后补 0）；
  3. 16 个 head 的卷积输出拼成宽度 d；
  4. GELU 后接 SwiGLU MLP，**不额外加 attention**；
  5. **保留标准 attention 输出 `o_proj(weighted V)`**，和上面的 V 卷积分支并行加回主干：
     `h = h + attn_out + conv_mlp_branch`。
- 没有 D=2d，没有 expand。
- E_in = [6400,1024]；最终 128；E_out = [6400,128]；不 tying。

## 理论统计

```text
params  = 79,839,680
MAC/seq = 105,114,501,120
logits  = [B, 1024, 6400]
```

## 代码

- 正式实现：`minimind_experiment/model.py`，model_type = `conv_compression_transformer`
- 独立参考：`minimind_experiment/models/conv_compression_transformer/model_cct_reference.py`

## 训练协议

- 数据/tokenizer/顺序/seed/context/optimizer/LR/warmup/eval/checkpoint 与既有 200M 实验一致
- 12,207 steps × 16,384 tokens = 199,999,488 tokens
- 结果目录（服务器）：`/root/semantic_pyramid/minimind_conv/results_final/conv_compression_transformer/`
- 运行目录：`runs/conv_compression_transformer/`

## 对比

首要对比 `transformer_baseline`；同时读取原 d8、gradual8 等历史结果，不重跑。
