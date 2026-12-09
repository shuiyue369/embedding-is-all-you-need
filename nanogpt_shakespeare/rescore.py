# -*- coding: utf-8 -*-
"""Re-score every 4.1 / baseline checkpoint on one fixed validation set.

The training logs evaluate on freshly sampled val batches (noise ~0.003 nat).
This script builds a single fixed set of 200 val batches and scores every
checkpoint on exactly the same tokens, so arm differences are not eval noise.

Baseline checkpoints are loaded into the manual-attention "diag" model (no
correction, fp32 weights) so that every arm shares the same attention kernel.
"""
import argparse
import json
import os
import pickle
import sys
from dataclasses import fields

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import GPT, GPTConfig  # noqa: E402

BASE = HERE
RUNS = os.path.join(BASE, "runs")
DATA = os.path.join(BASE, "..", "matrix_param_study", "data", "tinyshakespeare")
DEV = "cuda"
B, T = 64, 256
N_BATCHES = 200


def load_fixed_val():
    path = os.path.join(RUNS, "_fixed_val.pt")
    if os.path.exists(path):
        z = torch.load(path)
        return z["x"].reshape(-1, T), z["y"].reshape(-1, T)
    with open(os.path.join(DATA, "meta.pkl"), "rb") as f:
        pickle.load(f)
    val = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
    g = torch.Generator().manual_seed(20261122)
    ix = torch.randint(len(val) - T, (N_BATCHES, B), generator=g)
    xs = torch.stack([torch.stack([torch.from_numpy(val[int(i):int(i) + T].astype(np.int64))
                                   for i in row]) for row in ix])
    ys = torch.stack([torch.stack([torch.from_numpy(val[int(i) + 1:int(i) + 1 + T].astype(np.int64))
                                   for i in row]) for row in ix])
    xs, ys = xs.reshape(-1, T), ys.reshape(-1, T)
    torch.save({"x": xs, "y": ys, "ix": ix}, path)
    print("fixed val set:", tuple(xs.shape), "->", path)
    return xs, ys


def build(ckpt_path, mode_override=None):
    ck = torch.load(ckpt_path, map_location="cpu")
    mc = dict(ck["model_config"])
    allowed = {f.name for f in fields(GPTConfig)}
    mc = {k: v for k, v in mc.items() if k in allowed}
    if mode_override is not None:
        mc["self_obs"] = mode_override
    model = GPT(GPTConfig(**mc)).to(DEV)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        print("  load: missing", missing, "unexpected", unexpected)
    model.eval()
    return model, ck, mc


@torch.no_grad()
def evaluate(model, xs, ys, bs=32):
    total, n = 0.0, 0
    for i in range(0, len(xs), bs):
        x = xs[i:i + bs].to(DEV, non_blocking=True)
        y = ys[i:i + bs].to(DEV, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += float(loss) * len(x)
        n += len(x)
    return total / n


@torch.no_grad()
def collect(model, xs, tag):
    attns = [m for m in model.modules() if hasattr(m, "_collect")]
    if not attns:
        return {}
    for m in attns:
        m._collect = True
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model(xs[:32].to(DEV))
    out = []
    for li, m in enumerate(attns):
        d = m.last_diag
        if not d:
            continue
        np.savez(os.path.join(RUNS, "%s_L%d.npz" % (tag, li)),
                 alpha=d["alpha"].numpy(), entropy=d["entropy"].numpy(),
                 entropy_post=d.get("entropy_post", d["entropy"]).numpy(),
                 feats_mean=d["feats_mean"].numpy(),
                 beta_mean=(d["beta_mean"].numpy() if "beta_mean" in d else np.zeros((m.n_head, 1))))
        out.append({
            "layer": li,
            "alpha_mean": float(d["alpha"].mean()),
            "alpha_std_within": float(d["alpha"].std(dim=2).mean()),
            "alpha_std_all": float(d["alpha"].std()),
            "entropy_mean": float(d["entropy"].mean()),
            "entropy_std": float(d["entropy"].std()),
            "entropy_post_mean": float(d.get("entropy_post", d["entropy"]).mean()),
            "beta_mean": (float(d["beta_mean"].mean()) if "beta_mean" in d else 0.0),
            "heads": [{
                "alpha_mean": float(d["alpha"][:, h].mean()),
                "alpha_std_within": float(d["alpha"][:, h].std()),
                "entropy_mean": float(d["entropy"][:, h].mean()),
                "feats_mean": [float(v) for v in d["feats_mean"][h]],
            } for h in range(m.n_head)],
        })
        m._collect = False
    return {"layers": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-batches", type=int, default=N_BATCHES)
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()
    xs, ys = load_fixed_val()
    xs, ys = xs[:args.n_batches], ys[:args.n_batches]

    prefixes = ("base_4l128", "diag_", "so_temp_", "so_full_", "ctrl_")
    arms = []
    for name in sorted(os.listdir(RUNS)):
        d = name
        if not name.startswith(prefixes) or not os.path.isdir(os.path.join(RUNS, d)):
            continue
        if not os.path.exists(os.path.join(RUNS, d, "last.pt")):
            continue
        cfgp = os.path.join(RUNS, d, "config.json")
        mode = None
        if os.path.exists(cfgp):
            with open(cfgp, encoding="utf-8") as f:
                mode = json.load(f).get("model", {}).get("self_obs")
        if mode in (None, "none"):
            mode = "diag"   # baseline weights, same manual attention kernel
        arms.append((name, d, mode))
    print("discovered:", [a[0] for a in arms])
    results = []
    for name, d, override in arms:
        if args.only and args.only not in name:
            continue
        row = {"run": name}
        for which in ("last", "ckpt"):
            p = os.path.join(RUNS, d, which + ".pt")
            if not os.path.exists(p):
                continue
            model, ck, mc = build(p, override)
            loss = evaluate(model, xs, ys)
            row[which + "_val"] = loss
            row["params"] = sum(x.numel() for x in model.parameters())
            row["self_obs"] = mc.get("self_obs", "none")
            row["iter"] = ck.get("iter")
            print("%-18s %-5s val %.5f | params %d | mode %s" % (
                name, which, loss, row["params"], row["self_obs"]), flush=True)
            if which == "last":
                diag = collect(model, xs, name)
                if diag:
                    row["diag"] = diag
            del model
            torch.cuda.empty_cache()
        results.append(row)

    out = os.path.join(RUNS, "rescore.json")
    prev = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            prev = {z["run"]: z for z in json.load(f)}
    for r in results:
        prev[r["run"]] = r
    with open(out, "w", encoding="utf-8") as f:
        json.dump(list(prev.values()), f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
