#!/bin/bash
# 零样本 γ 敏感性：固定同一个检查点，强制不同 γ，看验证 loss
set -u
cd /root/exp/code
CUDA_VISIBLE_DEVICES=0 python3 - <<'EOF'
import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build
from train_gpt2 import Shards, val_batches

ck = torch.load("/root/exp/ckpt/r4rn_full.pt", map_location="cpu", weights_only=False)
sh = Shards(["/root/data/fineweb10B/fineweb_val_000000.bin"])
vb = val_batches(1337, sh, n_batch=12, bs=8)

@torch.no_grad()
def ev(m):
    m.eval(); tot = cnt = 0.0
    for x, y in vb:
        x, y = x.to("cuda"), y.to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = m.loss(x, y, chunk=128, reduction="sum")
        tot += float(s); cnt += c
    return tot / cnt

m = build(r=4, row_gamma=0.3).to("cuda")
m.load_state_dict(ck["model"], strict=False)
print(f"  检查点 step {ck.get('step')}")
print("  强制 γ      验证 loss    ppl")
base = None
for g in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2):
    with torch.no_grad():
        for b in m.blocks:
            b.gamma_raw.fill_(float(torch.log(torch.expm1(torch.tensor(g)))))
    l = ev(m)
    if base is None:
        base = l
    d = l - base
    print(f"  {g:5.2f}      {l:.4f}   {torch.tensor(l).exp():8.2f}   {d:+.4f}")
EOF
