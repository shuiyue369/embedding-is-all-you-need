"""打印各配置的参数量分解（不涉及前向/反向，纯计数）。"""

from __future__ import annotations

import argparse
import json
import os

import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(path: str) -> GPTConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return GPTConfig(**raw["model"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", default=None)
    args = ap.parse_args()

    paths = args.configs
    if not paths:
        cdir = os.path.join(HERE, "configs")
        paths = [os.path.join(cdir, n) for n in sorted(os.listdir(cdir)) if n.endswith(".json")]

    print(f"{'config':<28}{'L':>3}{'d':>5}{'total':>12}{'non-emb':>12}{'act':>8}")
    print("-" * 68)
    for p in paths:
        cfg = load_cfg(p)
        model = GPT(cfg)
        total = model.num_parameters()
        non_emb = model.num_parameters(non_embedding=True)
        act = model.activation_params()
        name = os.path.splitext(os.path.basename(p))[0]
        print(f"{name:<28}{cfg.n_layer:>3}{cfg.n_embd:>5}{total:>12,}{non_emb:>12,}{act:>8,}")
        del model


if __name__ == "__main__":
    main()
