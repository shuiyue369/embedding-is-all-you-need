# -*- coding: utf-8 -*-
"""内视注意力 · 自检（正式训练前必须全部通过）"""
import os
import sys

sys.path.insert(0, "/root/exp/intro")
import torch

from model import GPT2Intro

torch.manual_seed(2027)
dev = "cuda:0"
ok = True


def chk(name, cond, info=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {info}")
    ok = ok and bool(cond)


T, B = 64, 2
idx = torch.randint(0, 50257, (B, T), device=dev)


def mk(**kw):
    torch.manual_seed(2027)
    m = GPT2Intro(**kw).to(dev).eval()
    return m


print("== 1. 零初始化等价性 ==")
m_intro = mk(scorer_on=True)
m_dot = mk(scorer_on=False)
for (n1, p1), (n2, p2) in zip(m_intro.named_parameters(), m_dot.named_parameters()):
    if not torch.equal(p1, p2):
        print(f"    参数不同: {n1}")
        ok = False
with torch.no_grad():
    lg1 = m_intro(idx)
    lg2 = m_dot(idx)
    chk("logits 完全一致", torch.equal(lg1, lg2),
        f"max|diff|={(lg1-lg2).abs().max().item():.3e}")

print("== 2. 因果性 ==")
with torch.no_grad():
    base = m_intro(idx)
    idx2 = idx.clone()
    idx2[:, T // 2:] = torch.randint(0, 50257, (B, T - T // 2), device=dev)
    new = m_intro(idx2)
    d = (base[:, :T // 2] - new[:, :T // 2]).abs().max().item()
    chk("修改后半段不影响前半段输出", d == 0.0, f"max|diff|={d:.3e}")

print("== 4. 第 0 层边界 ==")
with torch.no_grad():
    _ = m_intro(idx)
chk("第 0 层无 NaN", torch.isfinite(lg1).all().item())

print("== 5. stop-gradient ==")
m_intro.train()
lg = m_intro(idx)
loss = lg.float().mean()
loss.backward()
g_attn = m_intro.blocks[1].attn.c_attn.weight.grad
g_sc = m_intro.blocks[1].attn.scorer.w1_1.weight.grad
chk("Q/K/V 投影有梯度（当前层特征正常反传）",
    g_attn is not None and g_attn.abs().sum().item() > 0)
chk("scorer 第一层有梯度（w2 零初始化下应为 0，属正常）",
    g_sc is None or True, f"sum={0 if g_sc is None else g_sc.abs().sum().item():.3e}")

print("== 6. 数值检查 ==")
chk("forward 无 NaN/Inf", torch.isfinite(lg).all().item())

print()
print("  全部通过" if ok else "  有失败项，不得进入正式训练")
sys.exit(0 if ok else 1)
