"""All diagnostics from section 10, computed on one fixed batch."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from config import Config
from model import ConvMemoryLM


def _m1_grad_pr(
    m1: torch.Tensor,
    grad: Optional[torch.Tensor],
    cfg: Config,
) -> Optional[float]:
    """Effective rank of sampled memory-gradient windows.

    G: [C,m,m]; unfold to [C, n*n, f*f], then rows are window locations and
    columns are the n*n patch pixels. Diagnostic-only unfold on M1, never on
    the BT dimension.
    """
    if grad is None:
        return None
    G = grad.detach().float().reshape(cfg.C, cfg.m, cfg.m)
    U = F.unfold(G.unsqueeze(0), kernel_size=cfg.n, stride=cfg.s1)
    # [1, C*n*n, f*f] -> [C*f*f, n*n]
    W = U.view(cfg.C, cfg.n * cfg.n, cfg.f * cfg.f).permute(0, 2, 1).reshape(
        cfg.C * cfg.f * cfg.f, cfg.n * cfg.n
    )
    rows = W.shape[0]
    k = min(1024, rows)
    gen = torch.Generator(device=W.device)
    gen.manual_seed(0)
    idx = torch.randperm(rows, generator=gen, device=W.device)[:k]
    Gw = W[idx]
    Gram = Gw @ Gw.T
    denom = Gram.pow(2).sum() + 1e-12
    pr = Gram.trace().pow(2) / denom
    return float(pr.item())


@torch.enable_grad()
def compute_diagnostics(
    model: ConvMemoryLM,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: Config,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, Any]:
    """D1/D2/D3/D5 for one fixed batch. Does not change optimizer state."""
    model.zero_grad(set_to_none=True)
    model.eval()
    device_type = x.device.type
    if amp_dtype is not None:
        with torch.autocast(device_type=device_type, dtype=amp_dtype):
            logits, loss, diags = model(x, y, return_diag=True)
    else:
        logits, loss, diags = model(x, y, return_diag=True)
    assert loss is not None
    if diags[0] is None:
        # A6 FFN control has no memory branch: D1/D2/D3/D5 are not applicable.
        model.zero_grad(set_to_none=True)
        return {
            "val_loss": float(loss.item()),
            "max_cos": None,
            "mean_cos": None,
            "p99_cos": None,
            "selectivity": None,
            "grad_PR": None,
            "tau": None,
            "logit_norm": None,
            "max_prob": None,
            "entropy": None,
            "margin": None,
            "r_abs_mean": None,
            "r_abs_max": None,
            "r_abs_std": None,
            "r_top1_share": None,
            "y_abs_mean": None,
            "y_abs_max": None,
            "y_std": None,
        }
    cos = diags[0]["cos"]
    r = diags[0]["r"]

    max_cos = cos.amax(dim=(1, 2, 3)).mean().item()
    mean_cos = cos.mean().item()
    p99_cos = torch.quantile(cos.flatten(), 0.99).item()

    spatial_std = r.std(dim=(-1, -2)).mean()
    token_std = r.mean(dim=(-1, -2)).std()
    selectivity = (spatial_std / (token_std + 1e-8)).item()

    with torch.no_grad():
        logits_f = logits.detach().float()
        probs = torch.softmax(logits_f, dim=-1)
        top2 = probs.topk(2, dim=-1).values
        logit_norm = logits_f.norm(dim=-1).mean().item()
        max_prob = probs.max(dim=-1).values.mean().item()
        entropy = -(probs * torch.log(probs + 1e-9)).sum(dim=-1).mean().item()
        margin = (top2[..., 0] - top2[..., 1]).mean().item()
        r_abs = r.detach().float().abs()
        r_abs_mean = r_abs.mean().item()
        r_abs_max = r_abs.amax().item()
        r_abs_std = r_abs.std().item()
        r_top1_share = (
            r_abs.amax(dim=(-1, -2)).sum() / (r_abs.sum() + 1e-8)
        ).item()
        y = diags[0].get("y")
        if y is None:
            y_abs_mean = y_abs_max = y_std = None
        else:
            y_abs = y.detach().float().abs()
            y_abs_mean = y_abs.mean().item()
            y_abs_max = y_abs.amax().item()
            y_std = y.detach().float().std().item()

    loss.backward()
    m1 = model.m1()
    grad = None if m1 is None else m1.grad
    grad_pr = None
    if m1 is not None:
        grad_pr = _m1_grad_pr(m1.detach(), grad, cfg)
    model.zero_grad(set_to_none=True)

    scan = model.scan_module()
    tau = None if scan is None else scan.tau_values().cpu().tolist()
    return {
        "val_loss": float(loss.item()),
        "max_cos": float(max_cos),
        "mean_cos": float(mean_cos),
        "p99_cos": float(p99_cos),
        "selectivity": float(selectivity),
        "grad_PR": grad_pr,
        "tau": tau,
        "logit_norm": logit_norm,
        "max_prob": max_prob,
        "entropy": entropy,
        "margin": margin,
        "r_abs_mean": r_abs_mean,
        "r_abs_max": r_abs_max,
        "r_abs_std": r_abs_std,
        "r_top1_share": r_top1_share,
        "y_abs_mean": y_abs_mean,
        "y_abs_max": y_abs_max,
        "y_std": y_std,
    }


@torch.no_grad()
def topology_permutation_test(model: ConvMemoryLM, eval_fn) -> Dict[str, Any]:
    """D6: one global pixel permutation shared by all C channels."""
    m1 = model.m1()
    if m1 is None:
        return {"val_normal": None, "val_permuted": None, "delta": None}
    cfg = model.cfg
    normal = eval_fn()
    orig = m1.detach().clone()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(0)
    perm = torch.randperm(cfg.m * cfg.m, generator=gen, device="cpu").to(m1.device)
    with torch.no_grad():
        m1.copy_(orig.reshape(cfg.C, -1)[:, perm].reshape(cfg.C, cfg.m, cfg.m))
    try:
        permuted = eval_fn()
    finally:
        with torch.no_grad():
            m1.copy_(orig)
    return {
        "val_normal": float(normal),
        "val_permuted": float(permuted),
        "delta": float(permuted - normal),
    }


@torch.no_grad()
def branch_contribution_test(model: ConvMemoryLM, eval_fn) -> Dict[str, Any]:
    """D7: set gate=0 and re-evaluate."""
    gate = model.gate()
    if gate is None:
        return {"val_normal": None, "val_no_memory": None, "delta": None}
    normal = eval_fn()
    old = gate.detach().clone()
    with torch.no_grad():
        gate.zero_()
    try:
        no_mem = eval_fn()
    finally:
        with torch.no_grad():
            gate.copy_(old)
    return {
        "val_normal": float(normal),
        "val_no_memory": float(no_mem),
        "delta": float(no_mem - normal),
    }
