# -*- coding: utf-8 -*-
"""10M token 全量验证：跑满约一千万 token 的平均交叉熵。"""
import sys
import math
import json

sys.path.insert(0, "/root/exp/code_v3")
import numpy as np
import torch

from gpt2_matrix import build
from train_gpt2 import Shards, T

CK = "/root/exp/ckpt/r2seq2.pt"
TARGET = 10_000_000
BS = 32


def eval_file(model, path, target_tokens=TARGET, seed=20261113, tag=""):
    m = model
    m.eval()
    E = m.wte.weight
    sh = Shards([path])
    n_tok = int(sh.lens[0])
    rng = np.random.default_rng(seed)
    tot, cnt, nb = 0.0, 0, 0
    with torch.no_grad():
        while cnt < target_tokens:
            offs = rng.integers(1000, n_tok - T - 2, size=BS)
            x, y = sh.batch([(0, int(o)) for o in offs])
            x = x.cuda(); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = m.logits(x)
            loss = torch.nn.functional.cross_entropy(
                lg.reshape(-1, lg.size(-1)).float(), y.reshape(-1), reduction="sum")
            tot += float(loss)
            cnt += y.numel()
            nb += 1
    avg = tot / cnt
    print(f"  {tag:<28} token {cnt:>10,}  批次 {nb:>4}  loss {avg:.4f}  ppl {math.exp(avg):.2f}",
          flush=True)
    return avg, cnt


ck = torch.load(CK, map_location="cpu", weights_only=False)
m = build(r=2, row_std=0.08, extra=True, mlp_row_bias=True, row_lora_q=0, readout="res").cuda()
m.load_state_dict(ck["model"])
g = ck["model"]["gate"].flatten().tolist()
tt = [0.0] + g + [0.0]
w = [1.0 / 2 + tt[i] - tt[i + 1] for i in range(2)]
print(f"  检查点 step {ck.get('step')}   读出权重 w = [{w[0]:.4f}, {w[1]:.4f}]")

out = {}
a, n1 = eval_file(m, "/root/data/fineweb10B/fineweb_val_000000.bin", tag="验证集 val_000000")
b, n2 = eval_file(m, "/root/data/fineweb10B/fineweb_train_000099.bin", tag="留出分片 train_000099")

with open("/root/exp/results/r2seq2_10m.json", "w") as f:
    json.dump({"step": ck.get("step"), "w": w, "val": a, "val_tokens": n1,
               "holdout": b, "holdout_tokens": n2}, f, indent=1)
print("  已写入 /root/exp/results/r2seq2_10m.json")
