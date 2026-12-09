"""Evaluate sharpness metrics from a checkpoint on one fixed diagnostic batch."""
from __future__ import annotations

import argparse
import json
import os

import torch

from config import Config
from diagnostics import compute_diagnostics
from model import ConvMemoryLM
from train import get_batch, load_data, resolve_amp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict.pop("f", None)
    cfg = Config(**cfg_dict)
    model = ConvMemoryLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    _, val_data, _ = load_data(cfg)
    gen = torch.Generator()
    gen.manual_seed(cfg.diag_seed)
    diag_x, diag_y = get_batch(val_data, cfg, gen, device)
    amp = resolve_amp(device, cfg)
    metrics = compute_diagnostics(model, diag_x, diag_y, cfg, amp)

    scan = model.scan_module()
    mem = model.blocks[0].memory
    extra = {}
    if scan is not None:
        extra["tau"] = [float(x) for x in scan.tau_values().cpu().tolist()]
        if hasattr(scan, "tau_norm"):
            extra["tau_norm"] = float(scan.tau_norm.detach().item())
    if hasattr(mem, "s_mem"):
        extra["s_mem"] = float(mem.s_mem.detach().item())
    proc = mem.processor
    if hasattr(proc, "slot_gain"):
        gain = proc.slot_gain.detach().float().flatten()
        extra["gain_p50"] = float(gain.quantile(0.5).item())
        extra["gain_p99"] = float(gain.quantile(0.99).item())
        extra["gain_ratio_p99_p50"] = extra["gain_p99"] / max(extra["gain_p50"], 1e-12)
    if hasattr(proc, "lcn_gamma"):
        gamma = proc.lcn_gamma.detach().float().flatten()
        extra["lcn_gamma_min"] = float(gamma.min().item())
        extra["lcn_gamma_max"] = float(gamma.max().item())

    out = {"name": args.name, "val_loss_diag": metrics["val_loss"], "sharpness": metrics, "extra": extra}
    print(json.dumps(out, indent=2))
    with open(f"sharpness_{args.name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
