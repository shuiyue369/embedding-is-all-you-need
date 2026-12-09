# -*- coding: utf-8 -*-
"""Post-training inspection: gates, memory statistics, gradient norms, quick eval."""

import argparse
import json
import math
import os

import torch
from torch.nn import functional as F

from data import load_dataset, make_batch, sample_starts
from generate import load_model
from model import BLOCK_SIZE, VOCAB_SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_path", default="data/tinyshakespeare/input.txt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, model_type, tok, ckpt = load_model(args.checkpoint, args.device)
    print("checkpoint:", args.checkpoint)
    print("model_type:", model_type, "| step:", ckpt.get("step"),
          "| best_val_loss:", ckpt.get("best_val_loss"))

    if model_type == "memory":
        gammas = [float(b.gamma.detach()) for b in model.blocks]
        print("eta_attn = %.5f | eta_mem = %.5f" % (
            float(model.eta_attn.detach()), float(model.eta_mem.detach())))
        print("gamma per layer:", " ".join("%.4f" % g for g in gammas))
        print("gamma mean %.4f | min %.4f | max %.4f" % (
            sum(gammas) / len(gammas), min(gammas), max(gammas)))
        m1 = torch.cat([b.M1.detach().reshape(-1) for b in model.blocks])
        m2 = torch.cat([b.M2.detach().reshape(-1) for b in model.blocks])
        print("M1: mean %.5f std %.5f (init std 1/n = 0.125)" % (m1.mean(), m1.std()))
        print("M2: mean %.5f std %.5f (init std 1/r = %.5f)" % (
            m2.mean(), m2.std(), 1.0 / model.blocks[0].r))
        print("M1 Frobenius per layer:", " ".join(
            "%.2f" % float(b.M1.detach().norm()) for b in model.blocks[:5]), "...")

    _, train_ids, val_ids = load_dataset(args.data_path, block_size=BLOCK_SIZE)
    gen = torch.Generator().manual_seed(12345)
    starts = sample_starts(len(train_ids), BLOCK_SIZE, 4, gen)
    x, y = make_batch(train_ids, starts, BLOCK_SIZE)
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), y.reshape(-1))
    loss.backward()
    print("probe batch loss: %.4f" % loss.item())

    if model_type == "memory":
        g1 = torch.cat([b.M1.grad.reshape(-1) for b in model.blocks])
        g2 = torch.cat([b.M2.grad.reshape(-1) for b in model.blocks])
        print("grad M1: norm %.4e | zero fraction %.4f" % (
            float(g1.norm()), float((g1 == 0).float().mean())))
        print("grad M2: norm %.4e | zero fraction %.4f" % (
            float(g2.norm()), float((g2 == 0).float().mean())))
        print("grad eta_attn %.4e | grad eta_mem %.4e | grad gamma[0] %.4e" % (
            float(model.eta_attn.grad), float(model.eta_mem.grad),
            float(model.blocks[0].gamma.grad)))


if __name__ == "__main__":
    main()
