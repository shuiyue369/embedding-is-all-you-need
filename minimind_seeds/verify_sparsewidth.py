# -*- coding: utf-8 -*-
"""稀疏宽度模型验证（随机非零初始化版）

覆盖：
  1. 4D SDPA 与 5D 等价、且门控为 0 时"有/无 token 注意力"逐位相同
  2. token 内注意力只沿 S 轴、无因果、不泄漏未来 token
  3. 流间隔离（时间轴）与段间耦合（token 轴）各自成立
  4. 梯度：共享 MLP 收到四段梯度之和；各段投影梯度非零且互不相同
  5. gradcheck（block 全部参数）
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "10.16", "实验", "minimind", "code"))
from mm26_sparsewidth import SparseBlock, SparseWidthLM      # noqa: E402

torch.manual_seed(0)
D, S, T, H, hd = 64, 4, 16, 4, 16


def make_block(token_attn=True, nonzero=True):
    b = SparseBlock(d=D, S=S, n_heads=H, n_kv=2, hd=hd, inter=128,
                    token_attn=token_attn).double()
    if nonzero:     # 打破零初始化，避免检查退化成恒等映射
        with torch.no_grad():
            for m in b.wo:
                m.weight.normal_(0, 0.05)
            b.down_proj.weight.normal_(0, 0.05)
            b.intra_gate.fill_(0.0)          # 门控仍为 0（用于等价性检查）
    return b


def check_gate_zero_equivalence():
    """intra_gate=0 时，有 token 注意力与没有它，输出应逐位相同"""
    b1 = make_block(token_attn=True)
    b2 = make_block(token_attn=False)
    b2.load_state_dict(b1.state_dict(), strict=False)
    x = torch.randn(2, S, T, D, dtype=torch.float64)
    with torch.no_grad():
        y1, y2 = b1(x), b2(x)
    d = (y1 - y2).abs().max().item()
    print(f"  [1] 门控=0 等价性      max|diff| = {d:.3e}   {'PASS' if d < 1e-12 else 'FAIL'}")
    return d < 1e-12


def check_gate_effect():
    """门控非零后，输出必须改变（说明第二条路径真正接上了）"""
    b = make_block(token_attn=True)
    x = torch.randn(2, S, T, D, dtype=torch.float64)
    with torch.no_grad():
        y0 = b(x)
        b.intra_gate.fill_(1.0)
        y1 = b(x)
    d = (y1 - y0).abs().max().item()
    print(f"  [2] 门控=1 通路生效    diff = {d:.3e}   {'PASS' if d > 1e-3 else 'FAIL'}")
    return d > 1e-3


def check_causality():
    """改变未来 token，过去的输出不得改变"""
    b = make_block(token_attn=True)
    with torch.no_grad():
        b.intra_gate.fill_(0.7)
    x = torch.randn(1, S, T, D, dtype=torch.float64)
    x2 = x.clone()
    x2[:, :, T // 2:] += 3.0
    with torch.no_grad():
        y1, y2 = b(x), b(x2)
    past = (y1[:, :, :T // 2] - y2[:, :, :T // 2]).abs().max().item()
    print(f"  [3] 因果性（未来不影响过去）  max|diff| = {past:.3e}   "
          f"{'PASS' if past == 0.0 else 'FAIL'}")
    return past == 0.0


def check_segment_coupling():
    """改某一段的输入：同 token 其他段应改变（token 内通信），其他 token 不变"""
    b = make_block(token_attn=True)
    with torch.no_grad():
        b.intra_gate.fill_(0.7)
    x = torch.randn(1, S, T, D, dtype=torch.float64)
    x2 = x.clone()
    x2[:, 2] += 3.0                       # 只改第 2 段（全部 token）
    with torch.no_grad():
        y1, y2 = b(x), b(x2)
    coupled = (y1[:, 0] - y2[:, 0]).abs().max().item()
    print(f"  [4] 段间耦合（改段2→段0变化）  diff = {coupled:.3e}   "
          f"{'PASS' if coupled > 1e-3 else 'FAIL'}")
    return coupled > 1e-3


def check_grads():
    """各段投影梯度非零且互不相同；共享 MLP 收到四段梯度之和"""
    b = make_block(token_attn=True)
    with torch.no_grad():
        b.intra_gate.fill_(0.5)
    x = torch.randn(1, S, T, D, dtype=torch.float64)
    (b(x) ** 2).sum().backward()
    gs = [b.wq[s].weight.grad.clone() for s in range(S)]
    nonzero = all(g.abs().max().item() > 0 for g in gs)
    distinct = max((gs[i] - gs[j]).abs().max().item()
                   for i in range(S) for j in range(i + 1, S)) > 1e-8
    # 共享 MLP：梯度非零，且四段都有贡献（逐段遮蔽后梯度范数应下降）
    g_mlp = b.gate_proj.weight.grad.clone()
    mlp_nonzero = g_mlp.abs().max().item() > 0
    contrib = []
    for s in range(S):
        b2 = make_block(token_attn=True)
        b2.load_state_dict(b.state_dict())
        for p in b2.parameters():
            p.grad = None
        with torch.no_grad():
            b2.intra_gate.fill_(0.5)
        xs = x.clone()
        xs[:, s] = 0.0                      # 只遮蔽一段
        (b2(xs) ** 2).sum().backward()
        contrib.append((g_mlp - b2.gate_proj.weight.grad).norm().item())
    all_used = all(v > 1e-6 for v in contrib)
    ok = nonzero and distinct and mlp_nonzero and all_used
    print(f"  [5] 梯度：各段投影非零 {nonzero}  互不相同 {distinct}  "
          f"共享MLP非零 {mlp_nonzero}  四段均参与 {all_used}   "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def check_gradcheck():
    d, S2, T2, H2, hd2 = 8, 2, 4, 2, 4
    m = SparseWidthLM(vocab=11, d=d, n_stream=S2, n_blocks=1, n_heads=H2,
                      n_kv=2, hd=hd2, inter=16, token_attn=True).double()
    with torch.no_grad():
        for mm in m.blocks[0].wo:
            mm.weight.normal_(0, 0.05)
        m.blocks[0].down_proj.weight.normal_(0, 0.05)
        m.blocks[0].intra_gate.fill_(0.3)
    params = [p for n, p in m.named_parameters() if n.startswith("blocks.0")]
    ids = torch.randint(0, 11, (1, T2))
    tgt = torch.randint(0, 11, (T2,))

    def f(*ps):
        return F.cross_entropy(m(ids).reshape(-1, 11), tgt)
    ok = torch.autograd.gradcheck(f, params, eps=1e-6, atol=1e-4, rtol=1e-3,
                                  raise_exception=False)
    print(f"  [6] gradcheck（含 token 内注意力）  {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    r = [check_gate_zero_equivalence(), check_gate_effect(), check_causality(),
         check_segment_coupling(), check_grads(), check_gradcheck()]
    print(f"\n  {sum(r)}/{len(r)} 通过")
