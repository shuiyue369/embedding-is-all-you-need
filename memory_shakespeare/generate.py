# -*- coding: utf-8 -*-
"""Sample text from a trained BaselineGPT or MemoryGPT checkpoint."""

import argparse
import os

import torch

from data import ByteTokenizer, CharTokenizer
from model import BLOCK_SIZE, BaselineConfig, BaselineGPT, MemoryConfig, MemoryGPT


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_type = ckpt["model_type"]
    cfg_dict = ckpt["model_config"]
    if model_type == "baseline":
        cfg = BaselineConfig(**cfg_dict)
        model = BaselineGPT(cfg)
    elif model_type == "memory":
        cfg = MemoryConfig(**cfg_dict)
        model = MemoryGPT(cfg, use_checkpoint=False)
    else:
        raise ValueError("unknown model_type %r" % (model_type,))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    tj = ckpt.get("tokenizer")
    if tj is not None and tj.get("kind") == "bytes":
        tokenizer = ByteTokenizer()
    else:
        tokenizer = CharTokenizer.from_json({"chars": ckpt["chars"]})
    return model, model_type, tokenizer, ckpt


@torch.no_grad()
def generate(model, tokenizer, prompt, num_tokens, temperature, device):
    unknown = sorted({ch for ch in prompt if ch not in tokenizer.stoi})
    if unknown:
        raise SystemExit("prompt contains characters outside the vocabulary: %r" % unknown)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    block_size = model.cfg.block_size
    out = list(ids)
    for _ in range(num_tokens):
        ctx = torch.tensor([out[-block_size:]], dtype=torch.long, device=device)
        logits = model(ctx)[0, -1].float() / max(temperature, 1e-6)
        probs = torch.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        out.append(nxt)
    return tokenizer.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--num_tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out_file", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model, model_type, tokenizer, ckpt = load_model(args.checkpoint, device)
    text = generate(model, tokenizer, args.prompt, args.num_tokens, args.temperature, device)

    print("model_type:", model_type, "| checkpoint step:", ckpt.get("step"),
          "| best_val_loss:", ckpt.get("best_val_loss"))
    print("=" * 70)
    print(text)

    out_file = args.out_file or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), "generated.txt"
    )
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(text)
    print("=" * 70)
    print("saved to", out_file)


if __name__ == "__main__":
    main()
