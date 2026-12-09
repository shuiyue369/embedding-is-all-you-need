# 矩阵参数 GPT · Tiny Shakespeare（4L / d=128）

> 状态：**代码已就绪，尚未跑训练**。只做了 2×32 token 的 CPU / CUDA 前向+反向冒烟，用来确认形状、初始 loss、梯度是否正常。
> 数据、代码全部在本目录内，不依赖外部仓库。

---

## 1. 一句话概括

标准 GPT 里每个标量参数 w 换成一个 2×2 矩阵 W；中间计算前先取行列式 det(W) 变回标量，于是主干（Attention / softmax / GELU / LayerNorm / 残差）仍是普通标量 Transformer。**只有最后读出**保留矩阵形态：h 与词嵌入矩阵按 d 加权求和得到一个 2×2，再取 det 得到 logit，最后正常 softmax。

    标量 GPT:   y = x · W^T                      W ∈ R^(out×in)
    矩阵版:     y = x · det(W)^T                  W ∈ R^(out×in×2×2)
    读出:       logit_v = (1/√d) · det( Σ_d h_d · E[v,d] )      E[v,d] ∈ R^(2×2)

---

## 2. 数据

Tiny Shakespeare（Karpathy char-level，nanoGPT 标准玩具集）：

| 项 | 值 |
|---|---|
| 字符数 | 1,115,394 |
| 词表 | 65（大小写字母、标点、空格、换行） |
| 划分 | 90% / 10%（与 nanoGPT prepare.py 相同） |
| train.bin | 1,003,854 tokens |
| val.bin | 111,540 tokens |
| 存储 | uint16 二进制 + meta.pkl |

数据是从工作区 adaptive_activation/data/ 直接复制的（四个文件 SHA256 逐一比对一致）；prepare.py 可以从 input.txt 重建出**字节级相同**的 train.bin / val.bin / meta.pkl（已验证）。

---

## 3. 模型架构（逐组件）

单个 Block（pre-LN，与 nanoGPT 一致）：

    x = x + Attn( LN1(x) )
    x = x + MLP ( LN2(x) )

| 组件 | 标量 GPT | 矩阵版（本实现） |
|---|---|---|
| Token embedding | Embedding(V,d)，权重 [V,d] | [V,d,2,2]，查表后逐元素 det → [V,d] |
| Position embedding | Embedding(T,d) | [T,d,2,2]，det → [T,d] |
| LayerNorm gain | [d]，初值 1 | [d,2,2]，gain_d = det(W_d)，初值 ≈1 |
| QKV 投影 | Linear(d,3d,bias=False) | [3d,d,2,2]，det → [3d,d]，再普通 matmul |
| Attention | 标准 causal softmax（SDPA） | 完全相同（标量） |
| 输出投影 | Linear(d,d) | [d,d,2,2]，det → [d,d] |
| MLP | Linear(d,4d) + GELU + Linear(4d,d) | 权重均为 [out,in,2,2]，det 后计算 |
| 读出 | tied head：h · E^T | logit_v = det(Σ_d h_d E[v,d]) / √d |
| softmax / loss | softmax + cross entropy | 完全相同（标量） |

**行列式**：det([[a,b],[c,d]]) = a·d − b·c，代码里用手写 det2()（比 torch.linalg.det 快，也便于自动求导）。

**权重绑定**：读出直接用 token embedding 的**原始 2×2**（不是 det 后的），所以嵌入矩阵在模型里承担两个角色：输入侧 det 成标量向量，输出侧参与矩阵加权和。这是按你的描述实现的。

**为什么读出要除以 √d**：Σ_d h_d E[v,d] 的每个元素量级是 √d，行列式是二次型、量级约 d × det_std。若不做处理，初始 logits 标准差 ≈2.56（实测），初始 loss ≈8.69；除以 √d 后 logits 标准差 ≈0.23、初始 loss ≈4.20，与标准 GPT 初始化一致。这是一个**固定温度**，不引入参数；可用 --readout-scale none 关掉，恢复字面版本。

---

## 4. 初始化（关键细节）

### 4.1 默认 iid：让 det(W) 的标准差等于 init_std

四个元素 iid N(0, s²) 时，det = ad − bc，Var(det) = 2s⁴。要让 det 的标准差 = 0.02：

    s = sqrt(0.02 / √2) ≈ 0.1189

实测：det(W) 的 mean ≈ 0，std = 0.0199~0.0201，p1/p99 ≈ ∓0.055——与基线 w ~ N(0, 0.02²) 同量级。注意 det 是两两乘积，分布是**重尾**的，训练时偶有 4~6σ 的有效权重，靠 LayerNorm、残差缩放和梯度裁剪兜底。

### 4.2 可选 --init schur：初始时与标量基线完全同分布

    W = [[w, e1],
         [e2, 1]]        det = w − e1·e2 ≈ w

w ~ N(0, 0.02²)，e ~ N(0, 0.01²)。这样初始时每个线性层的有效权重就是 w，模型函数与标量基线**同分布**，适合做「只改参数化、不改初始化」的严格对照。代价是矩阵结构带先验（一个对角元固定为 1），且权重衰减会让这个 1 慢慢缩小（见 §7）。

> 嵌入层固定用 iid（不受 --init 影响）：若嵌入也用 [[w,e],[e,1]]，LayerNorm 后的 Σ_d h_d ≈ 0 会让读出矩阵第二行 ≈0、初始 logits ≈0（实测 std 0.0048），所以只在隐藏层用 schur。

### 4.3 LayerNorm gain

W ~ I + N(0, 0.01²)，即 det ≈ 1。实测 gain 的 mean ≈1.000，std ≈0.013–0.016，min/max ≈0.95/1.05。四个元素在初始点都有非零梯度。

### 4.4 残差投影缩放

nanoGPT 对 c_proj 用 0.02/√(2L) 初始化；矩阵版把这个缩放加在**目标 det 标准差**上（L=4 时为 0.00707）。bias=False（nanoGPT shakespeare 配方），因此没有标量 bias 参数。

---

## 5. 参数量

| 配置 | 层数 | d | 头数 | 参数量 | 说明 |
|---|---|---|---|---|---|
| scalar_4l128 | 4 | 128 | 4 | **828,672** | 复现社区 ~1.72 的基线 |
| matrix_4l128 | 4 | 128 | 4 | **3,314,688** | 每个参数 ×4 = 4.00× |
| matrix_4l64 | 4 | 64 | 4 | **870,912** | 与标量 4L/128 基本等参（0.95×），做等参对照用 |
| scalar_6l384 | 6 | 384 | 6 | **10,745,088** | 「加强配置」基线 |
| matrix_6l384 | 6 | 384 | 6 | **42,980,352** | 加强配置 ×4 |

> 注意：在「先 det 再算」的规则下，隐藏层其实只是标量权重的 4→1 重参数化，**函数类和标量 GPT 相同**；真正改变函数形式的是读出的 det(Σ)。所以这个实验研究的是**参数化 / 优化动力学**，不是增加表达能力（读出头除外）。这一点在解释结果时要分清。

---

## 6. 训练配置

| config | batch × accum | block | iters | tokens | dropout | lr | 备注 |
|---|---|---|---|---|---|---|---|
| scalar_4l128 | 64 × 1 | 256 | 3000 | 49.15M | 0.0 | 1e-3 | 基线 |
| matrix_4l128 | 64 × 1 | 256 | 3000 | 49.15M | 0.0 | 1e-3 | 主实验 |
| matrix_4l64 | 64 × 1 | 256 | 3000 | 49.15M | 0.0 | 1e-3 | 等参对照 |
| scalar_6l384 | 32 × 2 | 256 | 5000 | 81.92M | 0.2 | 1e-3 | 对齐 nanoGPT |
| matrix_6l384 | 16 × 4 | 256 | 5000 | 81.92M | 0.2 | 1e-3 | 4GB 建议值 |

公共设置：AdamW（β1=0.9, β2=0.99, wd=0.1）、warmup 100–200、cosine 到 lr/10、grad clip 1.0、fp32、seed 1337。学习率调度按 train.py 里的 get_lr()。

---

## 7. 已知的坑 / 解释结果时要注意

1. **权重衰减对 det 是平方效应**：AdamW 的 decoupled wd 让矩阵元素每步乘 (1−lr·wd)，而 det 是两个元素的乘积，等效衰减约是标量的两倍。3000 步、lr=1e-3、wd=0.1 时元素缩小 ~26%，det 缩小 ~45%。若要做严格对照，可把矩阵那组的 --weight-decay 调到 0.05，或两组都设 0。
2. **det 重尾**：初始有效权重 p1/p99 ≈ ∓0.055（约 2.8σ），极少数会到 5–6σ；已用 LayerNorm + 残差缩放 + clip 1.0 兜底。若前几百步 loss 抖动，优先降 lr 或换 --init schur。
3. **读出的 1/√d 是温度**：关掉它（--readout-scale none）后初始 loss ≈8.69，训练会先花很多步把 logits 压下来；默认开启。
4. **dropout**：4L/128 配置默认 0（小模型常规做法）；矩阵版 3.3M 参数对 1MB 文本偏大，若 val 明显过拟合（train 远低于 val），加 --dropout 0.1。
5. **显存**：3.3M 模型 + batch 64×256 在 4GB 上很宽松；6L/384（43M 参数）请用 batch 16×4，OOM 时降到 8×8。读出那一步会临时生成 [B,T,V,2,2]（B=64,T=256,V=65 时约 17MB），可忽略。
6. **不要用全局 Python 3.13**：它的 torch 是 2.14.0+cpu（无 CUDA）。用下面这个 venv。

---

## 8. 怎么跑（本机已验证的环境）

本机虚拟环境（**已确认 CUDA 可用**）：

    C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe

- Python 3.9.13
- torch 2.5.1+cu121，torch.cuda.is_available() == True
- GPU：NVIDIA RTX 500 Ada Generation Laptop GPU，4094 MiB，sm_89

PowerShell：

    cd "C:\Users\34318\Desktop\embedding is all you need\matrix_param_study"
    $py = "C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"

    # 先跑 20 步测速 / 看显存（约几十秒）
    & $py train.py --config configs\matrix_4l128.py --max-iters 20 --eval-interval 10 --log-interval 1

    # 正式跑
    & $py train.py --config configs\matrix_4l128.py

    # 基线
    & $py train.py --config configs\scalar_4l128.py

    # 采样
    & $py sample.py --ckpt runs\matrix_4l128\ckpt.pt --prompt "ROMEO:" --max-new-tokens 300

输出：runs/<name>/ckpt.pt（best val）、last.pt、log.csv（iter,train,val,lr,elapsed）。

结构检查（不训练）：

    & $py inspect_model.py --config configs\matrix_4l128.py --smoke

预期：total 3,314,688，det(W) std ≈0.020，初始 loss ≈4.20，四个矩阵位置的梯度都非零。

---

## 9. 我验证了什么 / 没验证什么

**已验证（都是冒烟级，不是训练）**

- CPU 与 CUDA 上各跑了一次 2×32 token 前向+反向+一步 AdamW：loss 有限、四个矩阵元素梯度均非零。
- 参数量与上表一致；det 初始化统计与设计一致。
- prepare.py 重建的数据与复制的数据 **SHA256 完全一致**。
- 训练循环跑通 1–3 步（CPU）、resume 跑通、--no-matrix 覆盖跑通、sample.py 能加载 ckpt 生成。

**没验证**

- 没有跑任何真正的训练（3000 / 5000 步），所以**没有 val loss 数字**，也没有实测显存峰值与步时。第一次正式跑建议先 --max-iters 20，看 log.csv 里的步时和 nvidia-smi 显存，再决定 batch。

---

## 10. 如果你想要的是另一种「行列式读法」

当前实现是「**先把权重 det 成标量，再按标准 Transformer 算**」，对应你说的「转换成标量再去计算」。

另一种读法是「**先做矩阵加权和，再对每个输出取 det**」，即 y_o = det(Σ_i x_i W[o,i])。这会让每层输出量级变成 O(d)，需要额外的缩放/初始化，而且隐藏层就变成非线性二次型，不再是重参数化。如果你要的是这个，告诉我，改动集中在 MatrixLinear.forward（以及显存会明显上升）。

---

## 11. 文件清单

| 文件 | 作用 |
|---|---|
| model.py | 矩阵参数 GPT：det2、MatrixLinear/Embedding/LayerNorm、Attention/MLP/Block/GPT |
| train.py | 训练循环、AdamW、cosine、eval、ckpt、log.csv |
| configs/*.py | 5 个配置（scalar/matrix × 4L128、4L64、6L384） |
| prepare.py | Tiny Shakespeare → train.bin/val.bin/meta.pkl（可复现/校验） |
| inspect_model.py | 不训练，打印参数量、det 初始化统计、跑一次前向/反向 |
| sample.py | 从 ckpt 采样 |
| data/tinyshakespeare/ | input.txt + train.bin + val.bin + meta.pkl |
| requirements.txt | torch / numpy |
