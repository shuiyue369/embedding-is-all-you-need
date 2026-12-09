# -*- coding: utf-8 -*-
"""从 checkpoint 采样（可选）。python sample.py --ckpt runs/matrix_4l128/ckpt.pt --prompt "ROMEO:" """

import argparse
import pickle
import os

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(BASE, "runs", "matrix_4l128", "ckpt.pt"))
    ap.add_argument("--data-dir", default=os.path.join(BASE, "data", "tinyshakespeare"))
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]

    idx = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            logits, _ = model(idx[:, -model.block_size:])
            logits = logits[:, -1, :] / args.temperature
            if args.top_k:
                v, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    print(args.prompt + "".join(itos[int(i)] for i in idx[0, len(args.prompt):].tolist()))


if __name__ == "__main__":
    main()
