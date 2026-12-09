"""Phase A: checkpoint-only probes T1-T5. Does not train."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from config import Config
from model import ConvMemoryLM
from train import amp_context, get_batch, load_data, resolve_amp


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict.pop("f", None)
    cfg = Config(**cfg_dict)
    model = ConvMemoryLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, cfg, ckpt


def eval_full(
    model: ConvMemoryLM,
    val_data: torch.Tensor,
    cfg: Config,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    tau_scale: float = 1.0,
    intervention: Optional[str] = None,
    gate_scale: float = 1.0,
    lcn_override: Optional[str] = None,
) -> float:
    proc = model.blocks[0].memory.processor
    old_lcn = proc.lcn_mode
    if lcn_override is not None:
        proc.lcn_mode = lcn_override
    gen = torch.Generator()
    gen.manual_seed(cfg.eval_seed)
    total = 0.0
    try:
        with torch.no_grad():
            for _ in range(cfg.eval_iters):
                x, y = get_batch(val_data, cfg, gen, device)
                with amp_context(device, amp_dtype):
                    _, loss = model(
                        x, y, tau_scale=tau_scale,
                        intervention=intervention, gate_scale=gate_scale,
                    )
                assert loss is not None
                total += float(loss.item())
    finally:
        proc.lcn_mode = old_lcn
    return total / float(cfg.eval_iters)


def logits_rel_change(
    model: ConvMemoryLM,
    x: torch.Tensor,
    cfg: Config,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    tau_scale: float,
) -> float:
    with torch.no_grad():
        with amp_context(device, amp_dtype):
            base, _ = model(x, tau_scale=1.0)
            other, _ = model(x, tau_scale=tau_scale)
    base = base.float()
    other = other.float()
    return float((other - base).norm().item() / (base.norm().item() + 1e-12))


def grad_probe(
    model: ConvMemoryLM,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: Config,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, Optional[float]]:
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.enable_grad():
        with amp_context(device, amp_dtype):
            _, loss = model(x, y)
        assert loss is not None
        loss.backward()
    names = {
        "theta": "blocks.0.memory.scan.theta",
        "gate": "blocks.0.memory.gate",
        "m1": "blocks.0.memory.scan.m1",
        "w_out": "blocks.0.memory.w_out.weight",
        "stem": "blocks.0.memory.processor.stem.0.weight",
        "attn": "blocks.0.attn.q_proj.weight",
    }
    params = dict(model.named_parameters())
    out: Dict[str, Optional[float]] = {}
    for label, name in names.items():
        p = params.get(name)
        if p is None or p.grad is None:
            out[label] = None
        else:
            out[label] = float(p.grad.abs().mean().item())
    model.zero_grad(set_to_none=True)
    return out


def response_t3(
    model: ConvMemoryLM,
    diag_x: torch.Tensor,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, Any]:
    with torch.no_grad():
        with amp_context(device, amp_dtype):
            _, _, diags = model(diag_x, return_diag=True)
    r = diags[0]["r"].float()  # [BT,C,f,f], pre-LCN
    bt, c, f, _ = r.shape
    grand = r.mean()
    t_map = r.mean(0, keepdim=True)
    total_ss = (r - grand).pow(2).sum()
    common_ss = bt * (t_map - grand).pow(2).sum()
    tsf = float((1.0 - common_ss / (total_ss + 1e-12)).item())

    centered = (r - t_map).flatten(1)
    rc = F.normalize(centered, dim=1)
    gen = torch.Generator()
    gen.manual_seed(0)
    idx = torch.randperm(bt, generator=gen)[: min(512, bt)].to(r.device)
    sim = rc[idx] @ rc[idx].T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    pair_cos = float(sim[mask].mean().item())

    tsf_c: List[float] = []
    for ch in range(c):
        r_ch = r[:, ch]
        grand_ch = r_ch.mean()
        t_ch = r_ch.mean(0, keepdim=True)
        total_ch = (r_ch - grand_ch).pow(2).sum()
        common_ch = bt * (t_ch - grand_ch).pow(2).sum()
        tsf_c.append(float((1.0 - common_ch / (total_ch + 1e-12)).item()))
    return {
        "tsf": tsf,
        "pair_cos": pair_cos,
        "tsf_per_channel": tsf_c,
        "tsf_min": min(tsf_c),
        "tsf_max": max(tsf_c),
        "tsf_median": sorted(tsf_c)[len(tsf_c) // 2],
        "n_channels_below_0.1": sum(1 for v in tsf_c if v < 0.1),
    }


def m1_weight_pr(model: ConvMemoryLM, cfg: Config) -> Dict[str, float]:
    m1 = model.m1()
    assert m1 is not None
    m1 = m1.detach().float()
    u = F.unfold(m1.unsqueeze(0), kernel_size=cfg.n, stride=cfg.s1)
    w = u.view(cfg.C, cfg.n * cfg.n, cfg.f * cfg.f).permute(0, 2, 1).reshape(
        cfg.C * cfg.f * cfg.f, cfg.n * cfg.n
    )
    wc = w - w.mean(0, keepdim=True)
    gen = torch.Generator()
    gen.manual_seed(0)
    idx = torch.randperm(w.shape[0], generator=gen)[: min(1024, w.shape[0])].to(w.device)
    s = torch.linalg.svdvals(wc[idx].float())
    s2 = s.pow(2)
    pr = float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-12)).item())
    common_energy = float((w.mean(0).pow(2).sum() / (w.pow(2).sum() + 1e-12)).item())
    return {"PR_weight": pr, "common_energy": common_energy, "rows": int(w.shape[0])}


def m1_norm_summary(metrics_path: str) -> Dict[str, Any]:
    if not os.path.exists(metrics_path):
        return {"start": None, "end": None, "ratio": None}
    m = json.load(open(metrics_path))
    vals = [rec.get("m1_norm") for rec in m.get("records", []) if rec.get("m1_norm") is not None]
    if not vals:
        return {"start": None, "end": None, "ratio": None}
    return {
        "start": float(vals[0]),
        "end": float(vals[-1]),
        "ratio": float(vals[-1] / max(vals[0], 1e-12)),
        "curve": [(int(rec["step"]), float(rec["m1_norm"])) for rec in m.get("records", []) if rec.get("m1_norm") is not None],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "runs"
    targets = ["A0", "A1", "A4"]
    results: Dict[str, Any] = {"T1": {}, "T2": {}, "T3": {}, "T4": {}, "T5": {}}

    models: Dict[str, Tuple[ConvMemoryLM, Config]] = {}
    diag: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    val_data = None
    for name in ["A0", "A1", "A2", "A4"]:
        ckpt_path = os.path.join(root, f"{name}_seed1337", "checkpoint.pt")
        if not os.path.exists(ckpt_path):
            print("skip missing", name, ckpt_path)
            continue
        model, cfg, _ = load_model(ckpt_path, device)
        models[name] = (model, cfg)
        if val_data is None:
            train_data, val_data, vocab = load_data(cfg)
        gen = torch.Generator()
        gen.manual_seed(cfg.diag_seed)
        diag[name] = get_batch(val_data, cfg, gen, device)
        print("loaded", name, "f", cfg.f, "lcn", cfg.lcn_mode, "freeze", cfg.freeze_m1)

    assert val_data is not None

    print("=== T1 tau functional probe ===")
    for name in targets:
        if name not in models:
            continue
        model, cfg = models[name]
        amp = resolve_amp(device, cfg)
        x, y = diag[name]
        base_val = eval_full(model, val_data, cfg, device, amp)
        rows = []
        for s in [0.25, 0.5, 1.0, 2.0, 4.0]:
            rel = logits_rel_change(model, x, cfg, device, amp, s)
            val = eval_full(model, val_data, cfg, device, amp, tau_scale=s)
            rows.append({"tau_scale": s, "rel_logits": rel, "val": val})
        grads = grad_probe(model, x, y, cfg, device, amp)
        results["T1"][name] = {"base_val": base_val, "rows": rows, "grads": grads}
        print(name, "base", round(base_val, 4), "grad theta", grads.get("theta"), "w_out", grads.get("w_out"))
        for row in rows:
            print("  ", row["tau_scale"], "rel", row["rel_logits"], "val", round(row["val"], 6))

    print("=== T2 spatial interventions ===")
    interventions = [
        ("normal", None, None),
        ("T2a_a_perm", "a_perm", None),
        ("T2b_r_perm", "r_perm", None),
        ("T2c_r_mean", "r_mean", None),
        ("T2c_r_mean_lcn_none", "r_mean", "none"),
    ]
    for name in targets:
        if name not in models:
            continue
        model, cfg = models[name]
        amp = resolve_amp(device, cfg)
        vals = {}
        for label, intervention, lcn in interventions:
            vals[label] = eval_full(
                model, val_data, cfg, device, amp,
                intervention=intervention, lcn_override=lcn,
            )
        results["T2"][name] = vals
        print(name, {k: round(v, 4) for k, v in vals.items()})

    print("=== T3 variance decomposition ===")
    for name in ["A0", "A1", "A2"]:
        if name not in models:
            continue
        model, cfg = models[name]
        amp = resolve_amp(device, cfg)
        res = response_t3(model, diag[name][0], device, amp)
        results["T3"][name] = res
        print(name, "tsf", round(res["tsf"], 4), "pair_cos", round(res["pair_cos"], 4),
              "tsf range", round(res["tsf_min"], 4), round(res["tsf_max"], 4),
              "below0.1", res["n_channels_below_0.1"])

    print("=== T4 M1 weight diversity ===")
    for name in targets:
        if name not in models:
            continue
        model, cfg = models[name]
        res = m1_weight_pr(model, cfg)
        res["norm"] = m1_norm_summary(os.path.join(root, f"{name}_seed1337", "metrics.json"))
        results["T4"][name] = res
        print(name, "PR_weight", round(res["PR_weight"], 2), "common_energy", round(res["common_energy"], 4),
              "norm ratio", None if res["norm"]["ratio"] is None else round(res["norm"]["ratio"], 3))

    print("=== T5 gate scale ===")
    for name in targets:
        if name not in models:
            continue
        model, cfg = models[name]
        amp = resolve_amp(device, cfg)
        vals = {}
        for g in [0.5, 1.0, 2.0, 4.0]:
            vals[str(g)] = eval_full(model, val_data, cfg, device, amp, gate_scale=g)
        results["T5"][name] = vals
        print(name, {k: round(v, 4) for k, v in vals.items()})

    with open("phase_a_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lines: List[str] = []
    lines.append("# PHASE A: checkpoint-only probes")
    lines.append("")
    lines.append("All evaluations use the fixed eval RNG (seed 9999, 64 val batches). No training, no queue changes.")
    lines.append("")
    lines.append("## T1: tau_scale probe")
    lines.append("")
    lines.append("| Config | s | rel logits | val |")
    lines.append("|---|---:|---:|---:|")
    for name, data in results["T1"].items():
        for row in data["rows"]:
            lines.append(f"| {name} | {row['tau_scale']} | {row['rel_logits']:.3e} | {row['val']:.4f} |")
    lines.append("")
    lines.append("Gradient mean |g|:")
    lines.append("")
    lines.append("| Config | theta | gate | M1 | w_out | stem | attn |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, data in results["T1"].items():
        g = data["grads"]
        def fmt(v):
            return "N/A" if v is None else f"{v:.3e}"
        lines.append(f"| {name} | {fmt(g.get('theta'))} | {fmt(g.get('gate'))} | {fmt(g.get('m1'))} | {fmt(g.get('w_out'))} | {fmt(g.get('stem'))} | {fmt(g.get('attn'))} |")
    lines.append("")
    lines.append("## T2: spatial interventions")
    lines.append("")
    lines.append("| Config | normal | T2a a_perm | T2b r_perm | T2c r_mean | T2c with LCN off |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, vals in results["T2"].items():
        lines.append(f"| {name} | {vals['normal']:.4f} | {vals['T2a_a_perm']:.4f} | {vals['T2b_r_perm']:.4f} | {vals['T2c_r_mean']:.4f} | {vals['T2c_r_mean_lcn_none']:.4f} |")
    lines.append("")
    lines.append("Deltas versus normal:")
    lines.append("")
    lines.append("| Config | dT2a | dT2b | dT2c | dT2c_lcn_none |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, vals in results["T2"].items():
        b = vals["normal"]
        lines.append(f"| {name} | {vals['T2a_a_perm']-b:+.4f} | {vals['T2b_r_perm']-b:+.4f} | {vals['T2c_r_mean']-b:+.4f} | {vals['T2c_r_mean_lcn_none']-b:+.4f} |")
    lines.append("")
    lines.append("T2c caveat: with LCN full, a spatially constant map has zero variance and is normalized to zero, so T2c removes not only space but also the whole response. T2c with LCN off is the cleaner spatial-only control.")
    lines.append("")
    lines.append("## T3: token-specific variance")
    lines.append("")
    lines.append("| Config | tsf | pair_cos | tsf min | tsf max | channels <0.1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, res in results["T3"].items():
        lines.append(f"| {name} | {res['tsf']:.4f} | {res['pair_cos']:.4f} | {res['tsf_min']:.4f} | {res['tsf_max']:.4f} | {res['n_channels_below_0.1']} |")
    lines.append("")
    lines.append("## T4: M1 weight diversity and norm")
    lines.append("")
    lines.append("| Config | PR_weight | common_energy | M1 norm start | end | ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, res in results["T4"].items():
        n = res["norm"]
        def f(v):
            return "N/A" if v is None else f"{v:.4f}"
        lines.append(f"| {name} | {res['PR_weight']:.2f} | {res['common_energy']:.4f} | {f(n['start'])} | {f(n['end'])} | {f(n['ratio'])} |")
    lines.append("")
    lines.append("## T5: gate scale")
    lines.append("")
    lines.append("| Config | x0.5 | x1 | x2 | x4 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, vals in results["T5"].items():
        lines.append(f"| {name} | {vals['0.5']:.4f} | {vals['1.0']:.4f} | {vals['2.0']:.4f} | {vals['4.0']:.4f} |")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    t1_rels = [row["rel_logits"] for data in results["T1"].values() for row in data["rows"]]
    t1_vals = [row["val"] for data in results["T1"].values() for row in data["rows"]]
    if t1_rels:
        max_rel = max(t1_rels)
        val_span = max(t1_vals) - min(t1_vals)
        lines.append(f"- T1 max rel logits = {max_rel:.3e}, val span over tau_scale = {val_span:.4f}.")
        if max_rel < 1e-3:
            lines.append("- T1 verdict: tau is effectively dead (LCN full cancels the positive scale). B1 is justified.")
        else:
            lines.append("- T1 verdict: tau is not fully cancelled by LCN; inspect the val curve.")
    if "A0" in results["T2"]:
        d_full = results["T2"]["A0"]["T2c_r_mean"] - results["T2"]["A0"]["normal"]
        d_lcn = results["T2"]["A0"]["T2c_r_mean_lcn_none"] - results["T2"]["A0"]["normal"]
        lines.append(f"- T2c A0: delta with LCN full = {d_full:+.4f}; delta with LCN off = {d_lcn:+.4f}.")
        if d_lcn < 0.1:
            lines.append("- T2c verdict: after removing the LCN-zero confound, spatial structure is weak; B5b is not justified by this probe.")
        else:
            lines.append("- T2c verdict: spatial structure is still useful with LCN off; continue.")
    if "A0" in results["T3"]:
        t = results["T3"]["A0"]
        lines.append(f"- T3 A0 tsf = {t['tsf']:.4f}, pair_cos = {t['pair_cos']:.4f}, channels below 0.1 = {t['n_channels_below_0.1']}.")
    if "A0" in results["T4"]:
        t = results["T4"]["A0"]
        lines.append(f"- T4 A0 PR_weight = {t['PR_weight']:.2f}, common_energy = {t['common_energy']:.4f}, M1 norm ratio = {t['norm']['ratio']:.3f}.")
    if "A0" in results["T5"]:
        v = results["T5"]["A0"]
        best = min(v, key=lambda k: v[k])
        lines.append(f"- T5 A0 best gate scale = {best} (val {v[best]:.4f}).")
    lines.append("")
    lines.append("Raw JSON: phase_a_results.json")
    lines.append("")

    with open("PHASE_A.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote PHASE_A.md and phase_a_results.json")


if __name__ == "__main__":
    main()
