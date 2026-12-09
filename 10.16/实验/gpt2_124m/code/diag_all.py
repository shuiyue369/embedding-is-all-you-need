# -*- coding: utf-8 -*-
"""一次跑完机制诊断，输出 JSON（供 Word 报告直接引用）。

内容：
  1) 逐层行分化：输入层 + 12 个 block 输出的行有效秩、行间余弦、行变异占比
  2) 退化损失：把随 r 参数复位到恒等后的验证 loss（与 A 原样对比）
  3) 行参数范数

用法: python3 diag_all.py --ckpt /root/exp/ckpt/r4_full.pt [--out /root/exp/results/diag_r4.json]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt2_matrix import build                       # noqa: E402
from train_gpt2 import Shards, val_batches, T       # noqa: E402


def metrics(x):
    B, T_, r, d = x.shape
    z = x.float().reshape(-1, r, d)
    z = z[::max(1, z.shape[0] // 256)]
    ranks = []
    for M in z.cpu():
        sv = torch.linalg.svdvals(M)
        ranks.append(float(sv.sum() ** 2 / (sv ** 2).sum()))
    Mn = F.normalize(z, dim=2)
    C = Mn @ Mn.transpose(1, 2)
    iu = torch.triu_indices(r, r, 1)
    dev = (z - z.mean(dim=1, keepdim=True)).norm(dim=(1, 2))
    tot = z.norm(dim=(1, 2)).clamp_min(1e-9)
    return {"effrank": sum(ranks) / len(ranks),
            "cos": float(C[:, iu[0], iu[1]].mean()),
            "var_ratio": float((dev / tot).mean())}


@torch.no_grad()
def eval_loss(model, batches, dev, chunk=256):
    model.eval()
    tot, cnt = 0.0, 0
    for x, y in batches:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = model.loss(x, y, chunk=chunk, reduction="sum")
        tot += float(s)
        cnt += c
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/root/data/fineweb10B")
    ap.add_argument("--val-shard", default="fineweb_val_000000.bin")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="")
    ap.add_argument("--val-bs", type=int, default=8, help="评估 batch 大小（显存紧张时调小）")
    ap.add_argument("--val-nb", type=int, default=8)
    args = ap.parse_args()

    dev = "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    r = ck["r"]
    rg = float(ck.get("args", {}).get("row_norm", 0.0) or 0.0)
    model = build(r=r, row_gamma=rg).to(dev).eval()
    if rg > 0:
        print(f"  [注意] 该检查点带行归一化 γ={rg}，诊断按同样设置构建")
    model.load_state_dict(ck["model"])
    name = os.path.basename(args.ckpt)
    print(f"  {name}  r={r}  step={ck.get('step')}")

    out = {"ckpt": name, "r": r, "step": ck.get("step"),
           "params": sum(p.numel() for p in model.parameters())}

    # 行参数范数
    norms = {}
    for tag in ("row_emb", "gate", "bq", "bk", "bv", "n1g", "n2g", "Bp"):
        tot = 0.0
        for n, p in model.named_parameters():
            if n.split(".")[-1] == tag:
                tot += float(p.detach().float().norm())
        norms[tag] = tot
    out["param_norms"] = norms

    # 逐层分化
    sh = Shards([os.path.join(args.data_dir, args.val_shard)])
    x, _ = sh.batch([(0, 7), (0, 1007)])
    x = x.to(dev)
    caps = []
    hs = [b.register_forward_hook(lambda m, i, o: caps.append(o.detach()))
          for b in model.blocks]
    with torch.no_grad():
        inp = model.wte(x) + model.wpe(torch.arange(T, device=dev))[None]
        inp4 = inp[:, :, None, :]
        if r > 1:
            inp4 = inp4 + model.row_emb[None, None]
        model.forward_state(x)
    for h in hs:
        h.remove()
    layers = [metrics(inp4)] + [metrics(c) for c in caps]
    out["layers"] = layers
    print("  层  行有效秩  行间余弦  行变异")
    for i, m in enumerate(layers):
        tag = "in" if i == 0 else str(i - 1)
        print(f"  {tag:>3}  {m['effrank']:.3f}   {m['cos']:.4f}   {m['var_ratio']:.4f}")

    # 退化损失
    vb = val_batches(args.seed, sh, n_batch=args.val_nb, bs=args.val_bs)
    la = eval_loss(model, vb, dev)
    out["loss_raw"] = la
    print(f"  原样 loss {la:.4f}")
    if r > 1:
        model.zero_rows()
        lb = eval_loss(model, vb, dev)
        out["loss_degenerate"] = lb
        print(f"  行参数退化 loss {lb:.4f}   Δ(A−B) {la - lb:+.4f}")

    out_path = args.out or f"/root/exp/results/diag_{name.replace('.pt', '')}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  已写", out_path)


if __name__ == "__main__":
    main()
