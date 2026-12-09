# -*- coding: utf-8 -*-
"""Ablate the memory module of a trained MemoryGPT and re-measure validation loss.

Variants: full, eta_mem = 0, all gamma = 0, memory matrices permuted across layers.
"""

import argparse

import torch
from torch.nn import functional as F

from data import load_dataset, make_batch, sample_starts
from generate import load_model
from model import BLOCK_SIZE, VOCAB_SIZE


@torch.no_grad()
def eval_loss(model, val_ids, groups, device):
    model.eval()
    total, count = 0.0, 0
    for starts in groups:
        x, y = make_batch(val_ids, starts, BLOCK_SIZE)
        x, y = x.to(device), y.to(device)
        for i in range(len(starts)):
            logits = model(x[i:i + 1])
            loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE),
                                   y[i:i + 1].reshape(-1))
            total += loss.item()
            count += 1
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_path", default="data/tinyshakespeare/input.txt")
    ap.add_argument("--groups", type=int, default=20)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, model_type, tok, ckpt = load_model(args.checkpoint, device)
    if model_type != "memory":
        raise SystemExit("this ablation only applies to MemoryGPT checkpoints")

    _, _, val_ids = load_dataset(args.data_path, block_size=BLOCK_SIZE)
    gen = torch.Generator().manual_seed(2025)
    groups = [sample_starts(len(val_ids), BLOCK_SIZE, 12, gen) for _ in range(args.groups)]

    base = eval_loss(model, val_ids, groups, device)
    print("full            : %.4f" % base)

    saved_eta = float(model.eta_mem.detach())
    saved_gamma = [float(b.gamma.detach()) for b in model.blocks]
    saved_m1 = [b.M1.detach().clone() for b in model.blocks]

    with torch.no_grad():
        model.eta_mem.fill_(0.0)
    no_mem = eval_loss(model, val_ids, groups, device)
    print("eta_mem = 0     : %.4f  (%+.4f)" % (no_mem, no_mem - base))
    with torch.no_grad():
        model.eta_mem.fill_(saved_eta)

    with torch.no_grad():
        for b in model.blocks:
            b.gamma.fill_(0.0)
    gamma0 = eval_loss(model, val_ids, groups, device)
    print("all gamma = 0   : %.4f  (%+.4f)" % (gamma0, gamma0 - base))
    with torch.no_grad():
        for b, g in zip(model.blocks, saved_gamma):
            b.gamma.fill_(g)

    with torch.no_grad():
        for i, b in enumerate(model.blocks):
            b.M1.copy_(saved_m1[(i + 1) % len(saved_m1)])
    shuf = eval_loss(model, val_ids, groups, device)
    print("memory shuffled : %.4f  (%+.4f)" % (shuf, shuf - base))
    with torch.no_grad():
        for b, w in zip(model.blocks, saved_m1):
            b.M1.copy_(w)


if __name__ == "__main__":
    main()
