# -*- coding: utf-8 -*-
"""Aggregate the three runs, verify identical data checksums, write CSV and four plots."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


FIELDS = [
    "run", "model", "params_total", "params_blocks", "mac_per_sequence",
    "mac_per_token", "mac_total_forward", "mac_ratio_vs_baseline",
    "mac_total_forward_3x_estimate", "best_val_loss", "best_step",
    "final_val_loss", "final_val_ppl", "tokens_seen", "steps",
    "pure_train_sec", "e2e_sec", "pure_tokens_per_sec", "e2e_tokens_per_sec",
    "peak_mem_mb", "micro_batch_size", "grad_accumulation",
    "activation_checkpoint", "vocab_size",
]


def load_runs(runs_dir: Path) -> List[Dict]:
    runs = []
    for d in sorted(runs_dir.iterdir()):
        f = d / "run_summary.json"
        if not f.is_file():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        s["_dir"] = str(d)
        s["_metrics"] = str(d / "metrics.jsonl")
        runs.append(s)
    if not runs:
        raise SystemExit(f"no run_summary.json under {runs_dir}")
    order = {
        "transformer_baseline": 0,
        "semantic_conv_d8_iso_param": 1,
        "semantic_conv_d8": 2,
        "semantic_conv_d16": 3,
        "semantic_conv_d8_deep24": 4,
        "semantic_conv_d8_gradual8": 5,
        "semantic_conv_d8_multichannel": 6,
        "semantic_conv_d8_multichannel_minimal": 7,
        "conv_compression_transformer": 8,
        "conv_compress_transformer": 9,
        "conv_compress_transformer12": 10,
        "mlp_compress_transformer": 11,
    }
    runs.sort(key=lambda r: order.get(r.get("model", ""), 99))
    return runs


def check_checksums(runs: List[Dict]) -> None:
    base = runs[0]["data_checksums"]
    for r in runs[1:]:
        if r["data_checksums"] != base:
            raise SystemExit(
                f"data checksums differ between {runs[0]['run']} and {r['run']}; refusing to compare"
            )
    print(f"[summary] data checksums identical across {len(runs)} runs", flush=True)
    print(f"[summary] train_sha256={base['train_sha256']}", flush=True)
    print(f"[summary] val_sha256={base['val_sha256']}", flush=True)


def rows_for_csv(runs: List[Dict]) -> List[Dict]:
    baseline = next((r for r in runs if r["model"] == "transformer_baseline"), None)
    base_mac = baseline["mac_per_sequence"] if baseline else None
    out = []
    for r in runs:
        params_blocks = sum(int(x["params"]) for x in r.get("params_table", []))
        out.append({
            "run": r["run"],
            "model": r["model"],
            "params_total": int(r["params_total"]),
            "params_blocks": params_blocks,
            "mac_per_sequence": int(r["mac_per_sequence"]),
            "mac_per_token": int(r["mac_per_token"]),
            "mac_total_forward": int(r["mac_total_forward"]),
            "mac_ratio_vs_baseline": (int(r["mac_per_sequence"]) / base_mac) if base_mac else None,
            "mac_total_forward_3x_estimate": int(r["mac_total_forward_3x_estimate"]),
            "best_val_loss": float(r["best_val_loss"]),
            "best_step": int(r["best_step"]),
            "final_val_loss": float(r["final_val_loss"]),
            "final_val_ppl": float(r["final_val_ppl"]),
            "tokens_seen": int(r["tokens_seen"]),
            "steps": int(r["steps"]),
            "pure_train_sec": float(r["pure_train_sec"]),
            "e2e_sec": float(r["e2e_sec"]),
            "pure_tokens_per_sec": float(r["pure_tokens_per_sec"]),
            "e2e_tokens_per_sec": float(r["e2e_tokens_per_sec"]),
            "peak_mem_mb": float(r["peak_mem_mb"]),
            "micro_batch_size": int(r["micro_batch_size"]),
            "grad_accumulation": int(r["grad_accumulation"]),
            "activation_checkpoint": bool(r["activation_checkpoint"]),
            "vocab_size": int(r["vocab_size"]),
        })
    return out


def collect_batch_scans(runs_dir: Path) -> List[Dict]:
    rows = []
    for d in sorted(runs_dir.glob("batch_scan_*")):
        f = d / "batch_scan.json"
        if not f.is_file():
            continue
        obj = json.loads(f.read_text(encoding="utf-8"))
        for r in obj.get("results", []):
            row = dict(r)
            row["model"] = obj.get("model", d.name.replace("batch_scan_", ""))
            row["scan_steps"] = obj.get("scan_steps")
            rows.append(row)
    return rows


def threshold_rows(run: Dict, metrics: List[Dict], thresholds: List[float]) -> List[Dict]:
    out = []
    for thr in thresholds:
        hit = next((row for row in metrics if row["val_loss"] <= thr), None)
        if hit is None:
            out.append({"run": run["run"], "model": run["model"], "threshold": thr,
                        "reached": False})
        else:
            tokens = int(hit["tokens_seen"])
            out.append({
                "run": run["run"], "model": run["model"], "threshold": thr,
                "reached": True, "step": int(hit["step"]), "tokens": tokens,
                "mac": tokens * int(run["mac_per_token"]),
                "pure_train_sec": float(hit["pure_train_sec"]),
                "e2e_sec": float(hit["e2e_sec"]),
            })
    return out


def read_metrics(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("val_loss") is not None:
                rows.append(row)
    rows.sort(key=lambda x: x["step"])
    return rows


def plot_curves(runs: List[Dict], out_dir: Path) -> None:
    if not HAS_MPL:
        print("[summary] matplotlib unavailable; plots skipped", flush=True)
        return
    series = []
    for r in runs:
        m = read_metrics(r["_metrics"])
        series.append((r, m))
    specs = [
        ("val_loss_vs_tokens.png", "training tokens", lambda row, r: row["tokens_seen"]),
        ("val_loss_vs_mac.png", "estimated forward MAC", lambda row, r: row["tokens_seen"] * r["mac_per_token"]),
        ("val_loss_vs_pure_time.png", "pure training time (s)", lambda row, r: row["pure_train_sec"]),
        ("val_loss_vs_e2e_time.png", "end-to-end elapsed time (s)", lambda row, r: row["e2e_sec"]),
    ]
    for filename, xlabel, getx in specs:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        for r, rows in series:
            if not rows:
                continue
            xs = [getx(row, r) for row in rows]
            ys = [row["val_loss"] for row in rows]
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.5, label=r["model"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("validation loss")
        ax.set_title(f"Validation loss vs. {xlabel}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        print(f"[summary] wrote {out_dir / filename}", flush=True)


def plot_speed(runs: List[Dict], batch_rows: List[Dict], out_dir: Path) -> None:
    if not HAS_MPL:
        return
    models = [r["model"] for r in runs]
    pure = [r["pure_tokens_per_sec"] for r in runs]
    e2e = [r["e2e_tokens_per_sec"] for r in runs]
    x = list(range(len(models)))
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.38
    ax.bar([i - width / 2 for i in x], pure, width, label="pure training")
    ax.bar([i + width / 2 for i in x], e2e, width, label="end-to-end")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha="right")
    ax.set_ylabel("tokens / second")
    ax.set_title("Training throughput (higher is better)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_speed.png", dpi=160)
    plt.close(fig)
    print(f"[summary] wrote {out_dir / 'training_speed.png'}", flush=True)

    if batch_rows:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        by_model: Dict[str, List[Dict]] = {}
        for row in batch_rows:
            by_model.setdefault(row["model"], []).append(row)
        for model, rows in by_model.items():
            rows = sorted([r for r in rows if r.get("ok")], key=lambda r: r["micro_batch_size"])
            if not rows:
                continue
            ax.plot([r["micro_batch_size"] for r in rows],
                    [r["tokens_per_sec"] for r in rows],
                    marker="o", linewidth=1.6, label=model)
        ax.set_xlabel("micro_batch_size (effective 16 sequences/step)")
        ax.set_ylabel("pure training tokens / second")
        ax.set_title("Batch-size scan: throughput vs. micro-batch")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "training_speed_vs_micro_batch.png", dpi=160)
        plt.close(fig)
        print(f"[summary] wrote {out_dir / 'training_speed_vs_micro_batch.png'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="./runs")
    p.add_argument("--out_dir", default="./runs")
    p.add_argument("--no_plots", action="store_true")
    p.add_argument("--thresholds", default="4.8,4.6,4.4,4.2,4.0,3.8,3.6,3.4,3.2")
    args = p.parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    check_checksums(runs)
    rows = rows_for_csv(runs)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"[summary] wrote {out_dir / 'summary.csv'}", flush=True)

    thr_fields = ["run", "model", "threshold", "reached", "step", "tokens", "mac",
                  "pure_train_sec", "e2e_sec"]
    with open(out_dir / "thresholds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=thr_fields, extrasaction="ignore")
        w.writeheader()
        thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
        for r in runs:
            metrics = read_metrics(r["_metrics"])
            for row in threshold_rows(r, metrics, thresholds):
                w.writerow(row)
    print(f"[summary] wrote {out_dir / 'thresholds.csv'}", flush=True)

    print("\n| model | params | MAC/seq | MAC vs base | best val | final val | "
          "pure tok/s | e2e tok/s | peak MB |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for row in rows:
        ratio = row["mac_ratio_vs_baseline"]
        ratio_s = f"{ratio:.4f}x" if ratio is not None else "-"
        print(f"| {row['model']} | {row['params_total']:,} | {row['mac_per_sequence']:,} | "
              f"{ratio_s} | {row['best_val_loss']:.4f} | {row['final_val_loss']:.4f} | "
              f"{row['pure_tokens_per_sec']:,.0f} | {row['e2e_tokens_per_sec']:,.0f} | "
              f"{row['peak_mem_mb']:,.0f} |", flush=True)

    speed_fields = ["model", "run", "micro_batch_size", "grad_accumulation",
                    "activation_checkpoint", "params_total", "mac_per_sequence",
                    "mac_per_step", "pure_train_sec", "e2e_sec", "pure_tokens_per_sec",
                    "e2e_tokens_per_sec", "peak_mem_mb", "tokens_seen"]
    with open(out_dir / "training_speed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=speed_fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({**row, "mac_per_step": row["mac_per_sequence"] * 16})
    print(f"[summary] wrote {out_dir / 'training_speed.csv'}", flush=True)

    batch_rows = collect_batch_scans(runs_dir)
    bs_fields = ["model", "micro_batch_size", "grad_accumulation", "tokens_per_sec",
                 "peak_mem_mb", "ok", "scan_steps"]
    with open(out_dir / "batch_scan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bs_fields, extrasaction="ignore")
        w.writeheader()
        for row in batch_rows:
            w.writerow(row)
    if batch_rows:
        print(f"[summary] wrote {out_dir / 'batch_scan.csv'}", flush=True)

    if not args.no_plots:
        plot_curves(runs, out_dir)
        plot_speed(runs, batch_rows, out_dir)


if __name__ == "__main__":
    main()
