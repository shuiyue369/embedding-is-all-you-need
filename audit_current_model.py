"""针对当前 gpt2_matrix_v2.py 的独立补充审查；在服务器 CPU 上运行。"""
import copy
import torch
import torch.nn.functional as F

from gpt2_matrix_v2 import GPTConfig, MatrixGPT
from train_gpt2_r import loss_backward


def max_grad_diff(a, b):
    worst = 0.0
    name_worst = "none"
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb
        if pa.grad is None or pb.grad is None:
            assert pa.grad is None and pb.grad is None, na
            continue
        diff = (pa.grad - pb.grad).abs().max().item()
        if diff > worst:
            worst, name_worst = diff, na
    return worst, name_worst


torch.manual_seed(20261104)

# 1. 直接按用户原始残差公式计算每一行得分，不采用 gate_coef() 的等价变形。
cfg = GPTConfig(vocab_size=19, block_size=8, n_layer=1, n_head=2, d=16, r=4)
m = MatrixGPT(cfg).double().eval()
with torch.no_grad():
    m.gates.copy_(torch.tensor([0.31, -0.12, 0.47], dtype=torch.float64))
h = torch.randn(7, 4, 16, dtype=torch.float64)
s = torch.stack([h[:, k, :] @ m.wte[:, k, :].t() for k in range(4)], dim=1)
a, b, c = m.gates
ref = s[:, 0] + a * (s[:, 1] - s[:, 0]) + b * (s[:, 2] - s[:, 1]) + c * (s[:, 3] - s[:, 2])
with torch.no_grad():
    actual = m.head(h)
readout_diff = (actual - ref).abs().max().item()
print("1. 任意门控的原始残差读出公式: max|diff| = %.3e  %s" %
      (readout_diff, "PASS" if readout_diff < 1e-12 else "FAIL"))

m.zero_grad(set_to_none=True)
m.head(h).square().mean().backward()
gate_grad_ok = m.gates.grad is not None and bool(torch.isfinite(m.gates.grad).all()) and bool((m.gates.grad != 0).all())
print("2. 三个门控均获得非零有限梯度: %s (grad=%s)" %
      ("PASS" if gate_grad_ok else "FAIL", m.gates.grad.tolist() if m.gates.grad is not None else None))

# 3. 改变未来 token，当前位置及之前的输出必须逐值不变。
cfg_c = GPTConfig(vocab_size=97, block_size=8, n_layer=2, n_head=2, d=16, r=4)
mc = MatrixGPT(cfg_c).double().eval()
x1 = torch.randint(0, 97, (2, 8))
x2 = x1.clone()
x2[:, 4:] = torch.randint(0, 97, (2, 4))
with torch.no_grad():
    y1 = mc(x1).reshape(2, 8, 97)
    y2 = mc(x2).reshape(2, 8, 97)
prefix_diff = (y1[:, :4] - y2[:, :4]).abs().max().item()
print("3. causal 前缀不受未来 token 影响: max|diff| = %.3e  %s" %
      (prefix_diff, "PASS" if prefix_diff == 0.0 else "FAIL"))

# 4. chunk 仅为省显存，梯度应等于未分块的平均全词表 CE。
cfg_l = GPTConfig(vocab_size=31, block_size=8, n_layer=2, n_head=2, d=16, r=3)
m_full = MatrixGPT(cfg_l).float()
m_chunk = copy.deepcopy(m_full)
x = torch.randint(0, 31, (2, 8))
y = torch.randint(0, 31, (2, 8))
h_full = m_full.encode(x)
logits = m_full.head(h_full.reshape(-1, cfg_l.r, cfg_l.d))
loss_full = F.cross_entropy(logits.float(), y.reshape(-1))
loss_full.backward()
loss_chunk = loss_backward(m_chunk, x, y, accum=1, chunk=7, ckpt_head=False)
grad_diff, grad_name = max_grad_diff(m_full, m_chunk)
loss_diff = abs(loss_full.item() - loss_chunk)
print("4. chunk=7 与全量 CE: loss diff=%.3e, grad max diff=%.3e (%s)  %s" %
      (loss_diff, grad_diff, grad_name,
       "PASS" if loss_diff < 1e-6 and grad_diff < 2e-6 else "FAIL"))

# 5. r=1 时读出严格退化为普通的单行内积。
cfg_1 = GPTConfig(vocab_size=23, block_size=8, n_layer=1, n_head=2, d=16, r=1)
m1 = MatrixGPT(cfg_1).double().eval()
h1 = torch.randn(5, 1, 16, dtype=torch.float64)
with torch.no_grad():
    r1_diff = (m1.head(h1) - h1[:, 0] @ m1.wte[:, 0].t()).abs().max().item()
print("5. r=1 单行读出退化: max|diff| = %.3e  %s" %
      (r1_diff, "PASS" if r1_diff == 0.0 else "FAIL"))

ok = (readout_diff < 1e-12 and gate_grad_ok and prefix_diff == 0.0 and
      loss_diff < 1e-6 and grad_diff < 2e-6 and r1_diff == 0.0)
raise SystemExit(0 if ok else 1)
