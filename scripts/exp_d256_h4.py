# -*- coding: utf-8 -*-
"""d=256、每行 4 头（nh=64）的逐行注意力，扫 r = 4, 8, 16。

语义总维度 = r × 256：1024 / 2048 / 4096
参数量 ≈ 2.05M（三档几乎相同：emb_row 逐行共享、head 池化，都不随 r 变）
"""
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_depth_collapse  # noqa: F401
from exp_r_only import ROnlyLM, count_params, evaluate  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, make_batches, DEV  # noqa

OUT = os.path.join(os.path.dirname(HERE), "results", "d256_h4.json")
STEPS, BATCH, BLOCK, D, H = 5005, 64, 128, 256, 4
LR, SEED = 6e-4, 0
POEMS, VOCAB = 400000, 2500

poems = load_poems(POEMS)
stoi, itos = build_char_vocab(poems, max_vocab=VOCAB)
V = len(itos)
tr, va = poems[:-300], poems[-300:]
uniq = sum(len(p) for p in tr)
print(f"device={DEV} vocab={V} d={D} H={H} nh={D//H} steps={STEPS} "
      f"batch={BATCH} block={BLOCK} 唯一token={uniq/1e6:.2f}M", flush=True)
print(f"{'r':>4}{'语义维度':>10}{'参数量':>12}{'tok:par':>9}{'epoch':>8}"
      f"{'train':>9}{'val':>9}{'acc':>9}{'ppl':>10}{'秒':>7}", flush=True)

results = []
for r in (4, 8, 16):
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = ROnlyLM(V, r, D, n_blocks=2, p=200, p_out=256, mlp_hidden=256,
                    n_heads=H, norm="row", row_attn=True).to(DEV)
    npar = count_params(model)
    tok_seen = STEPS * BATCH * BLOCK
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.01)
    warm = max(20, int(STEPS * 0.06))
    g = random.Random(SEED + 1)
    gen = make_batches(tr, stoi, BLOCK, BATCH, g, STEPS)
    model.train()
    t0 = time.time()
    rl = 0.0
    for i, (x, y) in enumerate(gen):
        x, y = x.to(DEV), y.to(DEV)
        lr_now = LR * (i + 1) / warm if i < warm else \
            LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) /
                                                  max(1, STEPS - warm))))
        for gg in opt.param_groups:
            gg["lr"] = lr_now
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rl += loss.item()
        if (i + 1) % 500 == 0:
            print(f"    r={r} step {i+1}/{STEPS} loss {rl/(i+1):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    vl, vacc = evaluate(model, va, stoi, BLOCK)
    rec = {"r": r, "d": D, "heads": H, "nh": D // H, "sem_dim": r * D,
           "params": npar, "steps": STEPS, "tokens_seen": tok_seen,
           "token_param_ratio": round(tok_seen / npar, 1),
           "epochs_over_data": round(tok_seen / uniq, 2),
           "train_loss": round(rl / STEPS, 4), "val_loss": round(vl, 4),
           "val_acc": round(vacc, 4), "val_ppl": round(math.exp(min(vl, 20)), 2),
           "secs": round(time.time() - t0, 1)}
    results.append(rec)
    print(f"{r:>4}{r*D:>10}{npar:>12,}{rec['token_param_ratio']:>8.1f}:1"
          f"{rec['epochs_over_data']:>8.2f}{rec['train_loss']:>9.4f}"
          f"{rec['val_loss']:>9.4f}{rec['val_acc']*100:>8.2f}%"
          f"{rec['val_ppl']:>10.2f}{rec['secs']:>7.0f}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    del model, opt
    torch.cuda.empty_cache()

print("\nsaved", OUT, flush=True)
