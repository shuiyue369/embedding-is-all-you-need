# -*- coding: utf-8 -*-
"""逐层行分化诊断：看 r>1 的行是在哪一层被"平均"掉的。

对每个 block 输出 x (B,T,r,d) 计算：
  · 行有效秩 (Σσ)²/Σσ²（上限 r）
  · 行间余弦均值
  · 行变异占比 ||x − mean_j x|| / ||x||
另外单独看输入层（wte+wpe+row_emb）的行分化。

用法: python3 diag_layers.py --ckpt /root/exp/ckpt/r4_full.pt [--n 2]
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt2_matrix import build                      # noqa: E402
from train_gpt2 import Shards, T                   # noqa: E402


def metrics(x):
    """x: (B,T,r,d) → (effrank, cos, variation_ratio)"""
    B, T, r, d = x.shape
    z = x.float().reshape(-1, r, d)
    step = max(1, z.shape[0] // 256)
    z = z[::step]
    ranks = []
    for M in z.cpu():
        sv = torch.linalg.svdvals(M)
        ranks.append(float(sv.sum() ** 2 / (sv ** 2).sum()))
    Mn = F.normalize(z, dim=2)
    C = Mn @ Mn.transpose(1, 2)
    iu = torch.triu_indices(r, r, 1)
    cos = float(C[:, iu[0], iu[1]].mean())
    dev = (z - z.mean(dim=1, keepdim=True)).norm(dim=(1, 2))
    tot = z.norm(dim=(1, 2)).clamp_min(1e-9)
    var = float((dev / tot).mean())
    return sum(ranks) / len(ranks), cos, var


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/root/data/fineweb10B")
    ap.add_argument("--val-shard", default="fineweb_val_000000.bin")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    dev = "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    r = ck["r"]
    model = build(r=r).to(dev).eval()
    model.load_state_dict(ck["model"])
    print(f"  {os.path.basename(args.ckpt)}  r={r}  step={ck.get('step')}")

    sh = Shards([os.path.join(args.data_dir, args.val_shard)])
    x, _ = sh.batch([(0, 1000 * i + 7) for i in range(args.batch)])
    x = x.to(dev)

    caps = []
    hs = [b.register_forward_hook(lambda m, i, o: caps.append(o.detach()))
          for b in model.blocks]
    with torch.no_grad():
        # 复刻 forward_state，但把输入层也截下来
        inp = model.wte(x) + model.wpe(torch.arange(T, device=dev))[None]
        inp4 = inp[:, :, None, :]
        if r > 1:
            inp4 = inp4 + model.row_emb[None, None]
        model.forward_state(x)
    for h in hs:
        h.remove()

    e0, c0, v0 = metrics(inp4)
    print(f"  层  行有效秩   行间余弦   行变异占比")
    print(f"  in   {e0:6.3f}     {c0:.4f}     {v0:.4f}")
    for i, c in enumerate(caps):
        e, cs, v = metrics(c)
        print(f"  {i:<3d}  {e:6.3f}     {cs:.4f}     {v:.4f}")


if __name__ == "__main__":
    main()
