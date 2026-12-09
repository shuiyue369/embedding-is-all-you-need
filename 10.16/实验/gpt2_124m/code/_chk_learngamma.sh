#!/bin/bash
# 验证：可学习 gamma 的版本 (1) r=1 仍与 GPT-2 一致 (2) 能从旧检查点续上 (3) 初始化时复现固定 0.3 的行为
set -u
cd /root/exp/code
python3 - <<'EOF'
import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build, row_normalize

print(" 1) 参数与等价性")
for kw, nm in ((dict(r=1), "r=1"), (dict(r=1, row_gamma=0.3), "r=1+γ"),
               (dict(r=4, row_gamma=0.3), "r=4+γ")):
    torch.manual_seed(0)
    m = build(**kw)
    print(f"    {nm:8s} params {m.n_params():,}  gamma参数个数 {len(m.gammas())}")

torch.manual_seed(1337)
a = build(r=1); torch.manual_seed(1337); b = build(r=1, row_gamma=0.3)
idx = torch.randint(0, 50257, (1, 32))
with torch.no_grad():
    b.load_state_dict(a.state_dict(), strict=False)
    print(f"    r=1 加/不加 γ 的 logits 最大差: {float((a.logits(idx)-b.logits(idx)).abs().max()):.3e}")

print(" 2) 可学习 γ 初始化值")
m = build(r=4, row_gamma=0.3)
gs = m.gammas()
print(f"    12 层 γ = {[round(x,4) for x in gs]}")
print(f"    全部 = 0.3 ? {all(abs(x-0.3) < 1e-6 for x in gs)}")

print(" 3) 复现固定 γ 的行为")
torch.manual_seed(7)
x = torch.randn(2, 16, 4, 768)
with torch.no_grad():
    y_fixed = row_normalize(x, 0.3)
    g = F.softplus(m.blocks[0].gamma_raw)
    y_learn = row_normalize(x, g)
print(f"    row_normalize 差: {float((y_fixed-y_learn).abs().max()):.3e}")

print(" 4) 从旧检查点续训")
ck = torch.load("/root/exp/ckpt/r4rn_full.pt", map_location="cpu", weights_only=False)
m2 = build(r=4, row_gamma=0.3)
r = m2.load_state_dict(ck["model"], strict=False)
print(f"    旧检查点 step {ck.get('step')}  缺失键 {len(r.missing_keys)} 个，多余键 {len(r.unexpected_keys)} 个")
print(f"    缺失示例: {r.missing_keys[:3]}")
print(f"    载入后 γ = {[round(v,4) for v in m2.gammas()]}")
EOF
