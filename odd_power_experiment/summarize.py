"""汇总两次训练，核对对照条件并绘制 loss / 可学习 n 曲线。"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUNS = {"GELU": "gelu_baseline", "Learnable odd power": "odd_power_learnable"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_log(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    results = {label: read_json(HERE / "runs" / run / "result.json")
               for label, run in RUNS.items()}
    configs = {label: read_json(HERE / "runs" / run / "config.json")
               for label, run in RUNS.items()}
    logs = {label: read_log(HERE / "runs" / run / "log.csv")
            for label, run in RUNS.items()}

    base = "GELU"
    experiment = "Learnable odd power"
    for key in ("data_sha256", "characters", "vocab_size", "train_tokens", "val_tokens"):
        assert configs[base][key] == configs[experiment][key], key
    for key in ("seed", "max_iters", "tokens_seen"):
        assert results[base][key] == results[experiment][key], key
    base_model = {k: v for k, v in configs[base]["model"].items()
                  if k not in {"activation", "power"}}
    experiment_model = {k: v for k, v in configs[experiment]["model"].items()
                        if k not in {"activation", "power"}}
    assert base_model == experiment_model, "除激活外的模型配置不一致"
    ignored_train = {"run_name", "activation", "power"}
    base_train = {k: v for k, v in configs[base]["train"].items() if k not in ignored_train}
    experiment_train = {k: v for k, v in configs[experiment]["train"].items()
                        if k not in ignored_train}
    assert base_train == experiment_train, "训练超参数不一致"
    assert results[experiment]["parameters"] == results[base]["parameters"] + 1
    assert [row["iter"] for row in logs[base]] == [row["iter"] for row in logs[experiment]]

    delta = results[experiment]["best_val_loss"] - results[base]["best_val_loss"]
    summary = {
        "controlled_conditions_verified": True,
        "baseline": results[base],
        "experiment": results[experiment],
        "best_val_loss_delta_experiment_minus_baseline": delta,
        "best_val_loss_relative_delta_percent": 100.0 * delta / results[base]["best_val_loss"],
        "note": "Single-seed preliminary comparison; lower validation loss is better.",
    }
    (HERE / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (HERE / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["run_name", "activation", "parameters", "seed", "max_iters",
                  "tokens_seen", "best_iter", "best_val_loss", "final_train_loss",
                  "final_val_loss", "initial_power", "best_learned_power",
                  "final_learned_power", "elapsed_s", "max_gpu_memory_mb"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for result in results.values():
            writer.writerow(result)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {base: "#2563eb", experiment: "#ea580c"}
    for label, rows in logs.items():
        iterations = [int(row["iter"]) for row in rows]
        val_loss = [float(row["val_loss"]) for row in rows]
        axes[0].plot(iterations, val_loss, marker="o", markersize=3,
                     linewidth=1.8, label=label, color=colors[label])
    axes[0].set(title="Tiny Shakespeare validation loss",
                xlabel="Training iteration", ylabel="Cross-entropy loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    power_rows = logs[experiment]
    iterations = [int(row["iter"]) for row in power_rows]
    powers = [float(row["learned_power"]) for row in power_rows]
    axes[1].plot(iterations, powers, marker="o", markersize=4,
                 linewidth=2, color=colors[experiment])
    axes[1].set(title="Shared learnable exponent",
                xlabel="Training iteration", ylabel="n")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
