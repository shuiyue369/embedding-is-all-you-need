# 傅里叶相位自适应激活（Fourier-Tanh）实验区

> 目标：把 `tanh` 用傅里叶级数展开、取前 **8 项**为有效项，让**每条余弦的相位**成为可学习参数，
> 其余一切（数据、模型、超参、训练流程）与 nanoGPT char-level 基线**完全一致**，只改 MLP 的激活函数。
>
> **结果见 [RESULTS.md](RESULTS.md)**：8 组对比，相位可学 vs 冻结的差距是 0.093 nat。
> **全部原始数据见 [DATA.md](DATA.md)**（逐行训练曲线 + 逐层相位统计 + 傅里叶系数表，由 `make_data_md.py` 自动生成）。

---

## 1. 目录

```
adaptive_activation/
├── activations.py        # 傅里叶相位激活（核心），以及 gelu/tanh/relu 基线
├── model.py              # nanoGPT 同构 GPT，MLP 激活可插拔
├── train.py              # 训练循环（bf16 autocast / 梯度累积 / 4GB 卡适配）
├── count_params.py       # 各配置参数量分解
├── calibrate_fourier.py  # 校验 8 项截断的逼近精度、导出系数表
├── inspect_phases.py     # 训练后分析学到的相位
├── env_check.py          # 环境自检
├── configs/              # 5 个配置：gelu / tanh / fourier / fourier(共享相位) / enhanced
├── data/
│   ├── input.txt         # Tiny Shakespeare, 1,115,394 字符
│   ├── prepare.py        # char-level tokenizer
│   ├── train.bin         # 1,003,854 tokens (uint16)
│   ├── val.bin           # 111,540 tokens (uint16)
│   ├── meta.pkl          # vocab 65
│   └── fourier_coeffs.csv
└── out/                  # 训练输出（尚未生成）
```

---

## 2. 数学：tanh 的 8 项傅里叶级数

### 2.1 展开

tanh 是奇函数，在 `[-L, L]` 上的傅里叶级数只有正弦项：

$$
\tanh(x)\;\approx\;\sum_{n=1}^{N} b_n\sin\!\left(\frac{n\pi x}{L}\right),
\qquad
b_n=\frac{2}{L}\int_0^L \tanh(x)\sin\!\left(\frac{n\pi x}{L}\right)dx
$$

取 **L = π**（周期 2π，谐波就是整数频率 `n·x`，最"标准"的傅里叶展开），**N = 8**。
系数由 Simpson 复合公式在 float64 下数值积分得到（`activations.tanh_fourier_coefficients`，右端误差 < 1e-8）：

| n | b_n |
|---|------------|
| 1 | +1.07068170 |
| 2 | −0.23112637 |
| 3 | +0.22962645 |
| 4 | −0.15494506 |
| 5 | +0.12769095 |
| 6 | −0.10558575 |
| 7 | +0.09066567 |
| 8 | −0.07929121 |

### 2.2 把相位变成可学习参数

把第 n 项写成"带初相的余弦"：

$$
b_n\cos\!\left(\frac{n\pi x}{L}+\varphi_n\right)
=b_n\cos\varphi_n\cos\!\left(\tfrac{n\pi x}{L}\right)-b_n\sin\varphi_n\sin\!\left(\tfrac{n\pi x}{L}\right)
$$

- **幅度 b_n 固定**（register_buffer，不参与训练）→ 保持"这就是 tanh 的傅里叶系数"这件事不变；
- **相位 φ_n 可学习** → 网络自己决定每个谐波平移多少，等价于在 sin 基上叠加一个同频 cos 分量。

### 2.3 初始化 = tanh 的 8 项截断（关键等价）

取 **φ_n = −π/2**，由 `cos(θ−π/2)=sin θ` 得

$$
\sum_{n=1}^{8} b_n\cos\!\left(\tfrac{n\pi x}{L}-\tfrac{\pi}{2}\right)=\sum_{n=1}^{8} b_n\sin\!\left(\tfrac{n\pi x}{L}\right)
$$

所以**训练开始时，激活函数逐点等于 tanh 的 8 项傅里叶截断**，没有任何"额外"参数量级上的扰动；
之后梯度只沿相位方向走。

### 2.4 8 项截断本身有多准（实测，`calibrate_fourier.py`）

| 区间 | 最大绝对误差 | 平均绝对误差 |
|------|-------------|-------------|
| `|x| ≤ 1.5` | **0.0464** | 0.0257 |
| `|x| ≤ 2`   | 0.0668 | 0.0287 |
| `|x| ≤ 3`   | 0.2916 | 0.0471 |
| 在 x=0 的斜率 | 0.683（tanh 为 1.0） | — |

误差来源是数学本身而不是实现：tanh 在 ±L 处被周期性延拓后存在跳跃，系数以 `~1/n` 衰减，
N=8 时只能到这个精度。**`|x|>3` 后因为 Gibbs 现象会明显变差**（±π 处级数收敛到 0），
所以实现里留了 `clamp` 选项（把输入截到 ±L 再算，避免周期性外推），默认关闭以保持"纯傅里叶"。

### 2.5 参数量

| 模式 | 每个激活函数的相位参数 | 说明 |
|------|----------------------|------|
| `per_channel=true`（默认） | `4d × 8` | 隐层每个通道一条自己的相位曲线，逐特征自适应 |
| `per_channel=false` | `8` | 字面意义"每个余弦函数的相位"，全层共享一组 |

（激活作用在 `4×d` 的隐层上，所以逐通道时通道数是 `4d`：d=128 → 每层 512×8=4,096 个相位。）
4 层 d=128 时分别只增加 **16,384 / 32** 个参数（占总量 2.0% / 0.004%）。

---

## 3. 模型架构

### 3.1 结构（与 karpathy/nanoGPT `shakespeare_char` 逐层一致）

```
idx (B,T)
 └─ wte(idx) + wpe(pos)  [vocab 65 → 128]  + dropout
     └─ Block × 4
          x = x + Attn(LN(x))      # 4 heads, fused qkv, causal SDPA
          x = x + MLP(LN(x))       # Linear 128→512 → ACT → Linear 512→128
     └─ LN_f
     └─ lm_head 128→65   (weight tied with wte)
```

- pre-LayerNorm、残差 `1/sqrt(2·n_layer)` 缩放初始化、bias=False、dropout=0.0 —— 全部照搬 nanoGPT；
- 注意力用 `F.scaled_dot_product_attention(is_causal=True)`（数学等价，显存更省，4GB 卡必需）。

### 3.2 相对 nanoGPT 的**唯一**改动

```diff
 class MLP(nn.Module):
     def __init__(self, cfg):
         ...
-        self.gelu = nn.GELU()
+        self.act = build_activation(cfg.act, cfg.n_embd, **cfg.act_kwargs)

     def forward(self, x):
-        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))
+        return self.dropout(self.c_proj(self.act(self.c_fc(x))))
```

其余（embedding、attention、block、norm、init、lr schedule、batch、迭代数）一行没动。
`--act gelu` 跑出来的就是原版基线，用来验证"除激活外完全对齐"。

### 3.3 参数量（`count_params.py` 实测）

| 配置 | L / d | 总参数 | 非 embedding | 激活参数 |
|------|-------|--------|--------------|----------|
| `small_gelu` / `small_tanh` | 4 / 128 | 828,672 | 787,584 | 0 |
| `small_fourier` | 4 / 128 | 845,056 | 803,968 | 16,384 |
| `small_fourier_shared` | 4 / 128 | 828,704 | 787,616 | 32 |
| `enhanced_fourier` | 6 / 384 | 10,818,816 | 10,695,552 | 73,728 |

即"4 层 d=128 约 **83 万**参数"（≈80 万）、"加强版 **1077 万**参数"。

---

## 4. 数据集

- **Tiny Shakespeare**（Karpathy char-rnn 原版）：1,115,394 字符，词表 65，
  sha256 `86c4e6aa…c565ed`；
- 90/10 切分：训练 1,003,854 tokens，验证 111,540 tokens；
- char-level，没有 BPE、没有额外语料。

---

## 5. 训练配方与社区基线

| | small（本次主实验） | enhanced（对照上限） |
|---|---|---|
| 层数 / d / heads | 4 / 128 / 4 | 6 / 384 / 6 |
| block size | 256 | 256 |
| batch × 累积 | 32 × 2（等效 64） | 16 × 4（等效 64） |
| 迭代 | 3,000 | 5,000 |
| 优化器 | AdamW β=(0.9,0.99), wd=0.1 | 同左 |
| lr | 1e-3，warmup 100，cosine→1e-4 | 同左 |
| grad clip | 1.0 | 1.0 |
| 精度 | bf16 autocast | bf16 autocast |
| 参考 val loss | **≈1.72**（GELU 基线） | **≈1.478** |

> 注意：相位参数被排除在 weight decay 之外（角度不该被拉向 0），其余参数照旧。

---

## 6. 怎么跑（本地 4GB 卡）

**环境已确认可用**（我探测过，未训练）：

```
C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe
python 3.9.13 | torch 2.5.1+cu121 | RTX 500 Ada Laptop 4GB | bf16 ✓ | 空闲 3.1GB
```

```powershell
cd "C:\Users\34318\Desktop\embedding is all you need\adaptive_activation"
$py = "C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"

& $py env_check.py                                   # 环境自检
& $py calibrate_fourier.py                           # 傅里叶拟合精度
& $py count_params.py                                # 参数量
& $py train.py --config configs/small_gelu.json      # 基线，应落到 ~1.72
& $py train.py --config configs/small_fourier.json   # 傅里叶相位版
& $py inspect_phases.py out\small_fourier\ckpt.pt    # 看学到的相位
```

显存不够时依次降级：`--batch_size 24` → `16`（同时 `--grad_accum` 提到 4/8 保持等效 batch 64），
再不行 `--block_size 128`。日志在 `out/<config>/log.csv`，权重 `ckpt.pt`。

---

## 7. 显存与耗时预估

- 8,192 tokens/step；4 层 d=128 的前向+反向约 41 GFLOP/step；
- 4GB / Ada 上预计 **40–80 ms/step**，3,000 步约 **2–4 分钟**；
- 峰值显存主要来自 MLP 里 `(B,T,4d,8)` 的中间张量：bf16 下 32×256×512×8×2B ≈ **67 MB/层**，
  4 层约 270 MB，整体预计 **1.2–1.8 GB**（4GB 卡有余量）；
- 万一 OOM：`--batch_size 16 --grad_accum 4` 即可，等效 batch 不变。

---

## 8. 建议的实验矩阵（全部 3,000 步、同种子）

| # | act | 预期 |
|---|-----|------|
| 1 | `gelu` | 基线复现，~1.72 |
| 2 | `tanh` | 定性对照（同结构换标准 tanh） |
| 3 | `fourier_tanh` + 固定相位 | 纯 8 项截断，验证"不改相位"的上限 |
| 4 | `fourier_tanh` + 共享相位（8 个参数） | 字面版自适应 |
| 5 | `fourier_tanh` + 逐通道相位（16,384 参数） | 主实验 |
| 6 | 同 5，换种子 ×3 | 置信区间 |

---

## 9. 两个必须知道的坑

1. **周期性外推**：傅里叶级数是周期的。预激活超过 ±L 后函数会"绕回来"，形状完全失控。
   d=128 + LayerNorm 下预激活 std ≈ 0.2–1.0，几乎不会越界；但如果你放大 lr 或关掉 LayerNorm，
   请打开 `act_kwargs.clamp = 3.0`。
2. **8 项截断不是 tanh**：`|x|≤1.5` 内有 4.6% 的形状偏差、x=0 处斜率 0.68（tanh 是 1.0）。
   这是 1/n 衰减的必然结果。若想让初值更贴近 tanh，可把 `half_period` 调到 4.0
   （`|x|≤3` 的最大误差从 0.29 降到 0.09），代价是周期外推点前移到 ±4。
