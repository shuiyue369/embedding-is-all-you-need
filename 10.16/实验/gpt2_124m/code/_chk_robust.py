# -*- coding: utf-8 -*-
"""稳健性检验：换验证窗口（不同 seed）重测，确认优势不是固定 20 批的偶然。

对每个检查点：
  - 标准验证集（seed=1337，20×32，与训练时评估一致）
  - 另一组窗口（seed=9999，同样 20×32，但取样位置不同）
比较两模型在两组上的 loss 差。
"""
import os
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                        # noqa: E402
from train_gpt2 import Shards, val_batches           # noqa: E402


@torch.no_grad()
def evaluate(model, batches, dev="cuda", chunk=128):
    model.eval()
    tot = cnt = 0.0
    for x, y in batches:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = model.loss(x, y, chunk=chunk, reduction="sum")
        tot += float(s)
        cnt += c
    return tot / cnt


sh = Shards(["/root/data/fineweb10B/fineweb_val_000000.bin"])
SETS = {"seed1337": val_batches(1337, sh, n_batch=20, bs=8),
        "seed9999": val_batches(9999, sh, n_batch=20, bs=8)}

res = {}
for name, path in (("r=1", "/root/exp/ckpt/r1_full.pt"),
                   ("r4rn", "/root/exp/ckpt/r4rn_full.pt")):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    rg = float(ck.get("args", {}).get("row_norm", 0.0) or 0.0)
    m = build(r=ck["r"], row_gamma=rg).to("cuda")
    m.load_state_dict(ck["model"])
    res[name] = {}
    for tag, vb in SETS.items():
        res[name][tag] = evaluate(m, vb)
        print(f"  {name:5s} {tag:16s} step {ck.get('step'):>4}  loss {res[name][tag]:.4f}")
    del m
    torch.cuda.empty_cache()

print()
print("  两组验证窗口上的配对比较")
for tag in SETS:
    a, b = res["r=1"][tag], res["r4rn"][tag]
    print(f"  {tag:16s}  r=1 {a:.4f}   r4rn {b:.4f}   Δ {b-a:+.4f}   "
          f"ppl {torch.tensor(a).exp():.2f} → {torch.tensor(b).exp():.2f}")
