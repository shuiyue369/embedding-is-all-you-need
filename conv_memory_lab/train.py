"""Training, evaluation and diagnostics for the convolutional memory LM.

Protocol is fixed by the task: 2000 steps, micro batch 12, block 64,
AdamW 6e-4 -> 6e-5 cosine with 100 warmup steps, grad clip 1.0, bf16.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from config import Config, config_to_dict, get_config
from diagnostics import (
    branch_contribution_test,
    compute_diagnostics,
    topology_permutation_test,
)
from model import ConvMemoryLM

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _download_data(cfg: Config) -> None:
    os.makedirs(cfg.data_dir, exist_ok=True)
    if os.path.exists(cfg.data_path) and os.path.getsize(cfg.data_path) > 100_000:
        return
    print(f"[data] downloading TinyShakespeare -> {cfg.data_path}", flush=True)
    try:
        urllib.request.urlretrieve(DATA_URL, cfg.data_path)
    except Exception as exc:
        raise RuntimeError(
            f"could not download TinyShakespeare; place it at {cfg.data_path} "
            f"or run: curl -L {DATA_URL} -o {cfg.data_path}"
        ) from exc
    assert os.path.getsize(cfg.data_path) > 100_000


def load_data(cfg: Config) -> Tuple[torch.Tensor, torch.Tensor, str]:
    _download_data(cfg)
    with open(cfg.data_path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    assert len(chars) == cfg.expected_vocab, (
        f"expected vocab {cfg.expected_vocab}, got {len(chars)}"
    )
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    assert int(data.max()) < cfg.V
    n_train = int(len(data) * cfg.train_frac)
    train_data = data[:n_train]
    val_data = data[n_train:]
    assert len(train_data) > cfg.T + 2 and len(val_data) > cfg.T + 2
    return train_data, val_data, "".join(chars)


def get_batch(
    data: torch.Tensor,
    cfg: Config,
    generator: torch.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - cfg.T - 1
    ix = torch.randint(0, max_start, (cfg.B,), generator=generator).tolist()
    x = torch.stack([data[i:i + cfg.T] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + cfg.T] for i in ix])
    return x.to(device), y.to(device)


def resolve_amp(device: torch.device, cfg: Config) -> Optional[torch.dtype]:
    if device.type == "cuda" and cfg.dtype == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return None


def amp_context(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def _is_no_decay(name: str, param: nn.Parameter, norm_ids: set) -> bool:
    # Catching norm modules by parameter identity is robust even when a norm
    # sits inside nn.Sequential and its parameter name is just "1.weight".
    if id(param) in norm_ids:
        return True
    lower = name.lower()
    if name.endswith(".bias"):
        return True
    if "norm" in lower or "ln_" in lower:
        return True
    if name in ("token_emb.weight", "pos_emb.weight"):
        return True
    if name.endswith("theta") or name.endswith("gate"):
        return True
    if any(tok in name for tok in ("tau_norm", "lcn_gamma", "lcn_beta",
                                    "slot_gain", "slot_bias", "s_mem")):
        return True
    return False


def build_param_groups(
    model: ConvMemoryLM, cfg: Config
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    decay: List[Tuple[str, nn.Parameter]] = []
    no_decay: List[Tuple[str, nn.Parameter]] = []
    m1_group: List[Tuple[str, nn.Parameter]] = []
    norm_ids = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
            for p in module.parameters():
                norm_ids.add(id(p))
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".m1") or name == "m1":
            m1_group.append((name, p))
        elif _is_no_decay(name, p, norm_ids):
            no_decay.append((name, p))
        else:
            decay.append((name, p))

    groups: List[Dict[str, Any]] = []
    names: Dict[str, List[str]] = {}
    if decay:
        groups.append({
            "params": [p for _, p in decay],
            "weight_decay": cfg.weight_decay,
            "lr_mult": 1.0,
            "name": "decay",
        })
        names["decay"] = [n for n, _ in decay]
    if no_decay:
        groups.append({
            "params": [p for _, p in no_decay],
            "weight_decay": 0.0,
            "lr_mult": 1.0,
            "name": "no_decay",
        })
        names["no_decay"] = [n for n, _ in no_decay]
    if m1_group:
        groups.append({
            "params": [p for _, p in m1_group],
            "weight_decay": cfg.m1_weight_decay,
            "lr_mult": cfg.lr_mem_multiplier,
            "name": "m1",
        })
        names["m1"] = [n for n, _ in m1_group]
    assert groups, "no trainable parameters"
    return groups, names


def lr_at(step: int, cfg: Config) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    denom = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = float(step - cfg.warmup_steps) / float(denom)
    progress = min(1.0, max(0.0, progress))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def eval_loss(
    model: ConvMemoryLM,
    data: torch.Tensor,
    cfg: Config,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> float:
    model.eval()
    gen = torch.Generator()
    gen.manual_seed(cfg.eval_seed)
    total = 0.0
    for _ in range(cfg.eval_iters):
        x, y = get_batch(data, cfg, gen, device)
        with amp_context(device, amp_dtype):
            _, loss = model(x, y)
        assert loss is not None
        total += float(loss.item())
    return total / float(cfg.eval_iters)


def _m1_norm(model: ConvMemoryLM) -> Optional[float]:
    m1 = model.m1()
    if m1 is None:
        return None
    return float(m1.detach().norm().item())


def _gate_value(model: ConvMemoryLM) -> Optional[float]:
    gate = model.gate()
    if gate is None:
        return None
    return float(gate.detach().item())


def _fmt_float(x: Any, digits: int = 4) -> str:
    if x is None:
        return "N/A"
    return f"{float(x):.{digits}f}"


def _record(
    step: int,
    val_loss: float,
    diag: Dict[str, Any],
    model: ConvMemoryLM,
    rel_samples: List[Tuple[int, float]],
    cfg: Config,
) -> Dict[str, Any]:
    if step == 0:
        rel_values: List[float] = []
    else:
        rel_values = [v for s, v in rel_samples if step - cfg.eval_interval < s <= step]
    rel_update = float(sum(rel_values) / len(rel_values)) if rel_values else 0.0
    return {
        "step": step,
        "val_loss": float(val_loss),
        "max_cos": None if diag["max_cos"] is None else float(diag["max_cos"]),
        "mean_cos": None if diag["mean_cos"] is None else float(diag["mean_cos"]),
        "p99_cos": None if diag["p99_cos"] is None else float(diag["p99_cos"]),
        "selectivity": None if diag["selectivity"] is None else float(diag["selectivity"]),
        "grad_PR": diag["grad_PR"],
        "rel_update": rel_update,
        "rel_update_n": len(rel_values),
        "tau": diag["tau"],
        "m1_norm": _m1_norm(model),
        "gate": _gate_value(model),
        "logit_norm": diag.get("logit_norm"),
        "max_prob": diag.get("max_prob"),
        "entropy": diag.get("entropy"),
        "margin": diag.get("margin"),
        "r_abs_mean": diag.get("r_abs_mean"),
        "r_abs_max": diag.get("r_abs_max"),
        "r_abs_std": diag.get("r_abs_std"),
        "r_top1_share": diag.get("r_top1_share"),
        "y_abs_mean": diag.get("y_abs_mean"),
        "y_abs_max": diag.get("y_abs_max"),
        "y_std": diag.get("y_std"),
    }


def _log_line(log_path: str, msg: str) -> None:
    print(msg, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def train(cfg: Config, config_name: str) -> Dict[str, Any]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp(device, cfg)
    run_id = f"{config_name}_seed{cfg.seed}"
    run_dir = os.path.join(cfg.out_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("")

    _log_line(log_path, "=" * 78)
    _log_line(log_path, f"RUN {run_id} | device={device} | amp={amp_dtype}")
    _log_line(log_path, "=" * 78)
    _log_line(log_path, json.dumps(config_to_dict(cfg), indent=2, sort_keys=True))

    train_data, val_data, vocab = load_data(cfg)
    _log_line(
        log_path,
        f"[data] train={len(train_data)} val={len(val_data)} vocab={len(vocab)}",
    )

    model = ConvMemoryLM(cfg).to(device)
    rows = model.parameter_table()
    total = model.total_parameters()
    trainable = model.total_parameters(trainable_only=True)
    _log_line(log_path, f"{'component':52s} {'params':>12s}")
    _log_line(log_path, "-" * 66)
    for name, count in rows:
        _log_line(log_path, f"{name:52s} {count:12,d}")
    _log_line(log_path, "-" * 66)
    _log_line(log_path, f"{'TOTAL':52s} {total:12,d}")
    _log_line(log_path, f"{'TRAINABLE':52s} {trainable:12,d}")
    m1 = model.m1()
    if m1 is not None:
        m1_count = m1.numel()
        _log_line(
            log_path,
            f"M1={m1_count:,d} ({m1_count / total * 100:.2f}% of total)",
        )
    expected = cfg.param_count_expected
    if expected is not None:
        assert total == expected, f"parameter count {total} != expected {expected}"
        _log_line(log_path, f"PARAM CHECK OK ({expected:,d})")

    groups, group_names = build_param_groups(model, cfg)
    for gname in ("decay", "no_decay", "m1"):
        if gname in group_names:
            _log_line(log_path, f"[optim:{gname}] {len(group_names[gname])} tensors")
            for name in group_names[gname]:
                _log_line(log_path, f"  - {name}")
    optimizer = torch.optim.AdamW(
        groups, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps
    )

    diag_gen = torch.Generator()
    diag_gen.manual_seed(cfg.diag_seed)
    diag_x, diag_y = get_batch(val_data, cfg, diag_gen, device)

    records: List[Dict[str, Any]] = []
    rel_samples: List[Tuple[int, float]] = []
    m1_init_norm = _m1_norm(model)
    _log_line(log_path, f"[init] m1_norm={_fmt_float(m1_init_norm)}")

    val0 = eval_loss(model, val_data, cfg, device, amp_dtype)
    diag0 = compute_diagnostics(model, diag_x, diag_y, cfg, amp_dtype)
    rec0 = _record(0, val0, diag0, model, rel_samples, cfg)
    records.append(rec0)
    _log_line(
        log_path,
        f"[step 0000] val={val0:.4f} max_cos={_fmt_float(rec0['max_cos'])} "
        f"sel={_fmt_float(rec0['selectivity'])} PR={_fmt_float(rec0['grad_PR'], 2)}",
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_gen = torch.Generator()
    train_gen.manual_seed(cfg.seed)
    step_times: List[float] = []
    t_train_start = time.perf_counter()
    model.train()

    for step in range(1, cfg.max_steps + 1):
        lr = lr_at(step - 1, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr * float(group.get("lr_mult", 1.0))

        x, y = get_batch(train_data, cfg, train_gen, device)
        optimizer.zero_grad(set_to_none=True)
        do_rel = (m1 is not None) and ((step - 1) % 5 == 0)
        m1_before = None
        if do_rel:
            m1_before = m1.detach().clone()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with amp_context(device, amp_dtype):
            _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)

        if do_rel and m1_before is not None:
            assert m1 is not None
            denom = float(m1_before.norm().item()) + 1e-12
            rel = float((m1.detach() - m1_before).norm().item()) / denom
            rel_samples.append((step, rel))

        if step % cfg.log_interval == 0:
            _log_line(
                log_path,
                f"[step {step:04d}] loss={loss.item():.4f} lr={lr:.2e} "
                f"{dt * 1000:.1f}ms m1_norm={_fmt_float(_m1_norm(model))} "
                f"gate={_fmt_float(_gate_value(model), 4)}",
            )

        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val = eval_loss(model, val_data, cfg, device, amp_dtype)
            diag = compute_diagnostics(model, diag_x, diag_y, cfg, amp_dtype)
            rec = _record(step, val, diag, model, rel_samples, cfg)
            records.append(rec)
            tau = rec["tau"]
            tau_txt = "N/A" if tau is None else f"{min(tau):.3f}..{max(tau):.3f}"
            _log_line(
                log_path,
                f"[eval step={step:04d}] val={val:.4f} max_cos={_fmt_float(rec['max_cos'])} "
                f"mean_cos={_fmt_float(rec['mean_cos'])} sel={_fmt_float(rec['selectivity'])} "
                f"PR={_fmt_float(rec['grad_PR'], 2)} rel={rec['rel_update']:.3e} "
                f"tau={tau_txt} m1_norm={_fmt_float(rec['m1_norm'])}",
            )
            model.train()

    t_train_end = time.perf_counter()
    val_final = records[-1]["val_loss"]
    m1_final_norm = _m1_norm(model)
    m1_ratio = None
    if m1_init_norm and m1_final_norm is not None:
        m1_ratio = m1_final_norm / max(m1_init_norm, 1e-12)
        if m1_ratio > 3.0:
            _log_line(
                log_path,
                f"WARNING: ||M1|| grew {m1_ratio:.2f}x (>3x); inspect denominator.",
            )
    peak_mem = None
    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    model.eval()
    eval_fn = lambda: eval_loss(model, val_data, cfg, device, amp_dtype)
    d6 = topology_permutation_test(model, eval_fn)
    d7 = branch_contribution_test(model, eval_fn)
    _log_line(
        log_path,
        f"[D6] normal={_fmt_float(d6['val_normal'])} "
        f"permuted={_fmt_float(d6['val_permuted'])} delta={_fmt_float(d6['delta'])}",
    )
    _log_line(
        log_path,
        f"[D7] normal={_fmt_float(d7['val_normal'])} "
        f"no_memory={_fmt_float(d7['val_no_memory'])} delta={_fmt_float(d7['delta'])}",
    )

    metrics: Dict[str, Any] = {
        "run_id": run_id,
        "config_name": config_name,
        "config": config_to_dict(cfg),
        "data": {
            "train_chars": int(len(train_data)),
            "val_chars": int(len(val_data)),
            "vocab": len(vocab),
        },
        "param_table": [{"name": n, "params": c} for n, c in rows],
        "total_params": int(total),
        "trainable_params": int(trainable),
        "m1_params": None if m1 is None else int(m1.numel()),
        "m1_fraction": None if m1 is None else float(m1.numel() / total),
        "training": {
            "max_steps": cfg.max_steps,
            "peak_mem_mb": peak_mem,
            "mean_step_s": float(sum(step_times) / max(1, len(step_times))),
            "median_step_s": float(sorted(step_times)[len(step_times) // 2])
            if step_times else None,
            "total_train_s": float(t_train_end - t_train_start),
            "m1_norm_init": m1_init_norm,
            "m1_norm_final": m1_final_norm,
            "m1_norm_ratio": m1_ratio,
            "amp_dtype": None if amp_dtype is None else str(amp_dtype),
            "device": str(device),
        },
        "records": records,
        "rel_samples": [{"step": s, "rel_update": v} for s, v in rel_samples],
        "final": {
            "val_loss": float(val_final),
            "D6": d6,
            "D7": d7,
        },
    }

    if cfg.save_checkpoint:
        ckpt_path = os.path.join(run_dir, "checkpoint.pt")
        torch.save(
            {
                "model": model.state_dict(),
                "config": config_to_dict(cfg),
                "config_name": config_name,
                "val_loss": float(val_final),
            },
            ckpt_path,
        )
        _log_line(log_path, f"[save] {ckpt_path}")

    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    _log_line(log_path, f"[save] {metrics_path}")
    _log_line(
        log_path,
        f"DONE {run_id}: val={val_final:.4f} peak_mem={_fmt_float(peak_mem, 1)}MB "
        f"mean_step={metrics['training']['mean_step_s'] * 1000:.1f}ms",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="baseline")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--override", action="append", default=[])
    p.add_argument("--out_dir", default=None)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max_steps", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(args.config, args.override)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.device is not None:
        cfg.device = args.device
    if args.max_steps is not None:
        cfg.max_steps = int(args.max_steps)
    cfg.__post_init__()
    train(cfg, args.config)


if __name__ == "__main__":
    main()
