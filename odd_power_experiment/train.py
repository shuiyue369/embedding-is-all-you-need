"""Tiny-Shakespeare 字符级 GPT：GELU 基线与奇对称幂激活对照。

奇对称幂激活：f_n(x) = sign(x) * |x|^n。
n=softplus(raw_power)>0，是全模型 MLP 共享的可学习参数；--power 仅指定初始值。
例如初始 n=2 时，训练从 f_2(x)=x|x| 开始，随后自行学习 n。

示例：
  python train.py --smoke-test --device cuda
  python train.py --activation gelu --run-name gelu --max-iters 3000
  python train.py --activation odd_power --power 2 --run-name odd_power_learnable --max-iters 3000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "input.txt"


class OddPower(nn.Module):
    """f_n(x)=sign(x)|x|^n；n=softplus(raw_power) 是可学习参数。"""

    def __init__(
        self, initial_power: float = 2.0, raw_power: Optional[nn.Parameter] = None
    ) -> None:
        super().__init__()
        if not math.isfinite(initial_power) or initial_power <= 0.0:
            raise ValueError("初始 power 必须是 > 0 的有限数")
        if raw_power is None:
            # softplus 的逆，使训练开始时的 n 等于 initial_power。
            initial = math.log(math.expm1(initial_power))
            raw_power = nn.Parameter(torch.tensor(initial, dtype=torch.float32))
        self.raw_power = raw_power

    def power(self) -> torch.Tensor:
        return F.softplus(self.raw_power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # float32 计算可避免 bf16 幂运算溢出；clamp 避免 x=0 时 n 的梯度出现 NaN。
        x_float = x.float()
        y = torch.sign(x_float) * x_float.abs().clamp_min(1e-12).pow(self.power())
        return y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"learned_power={self.power().item():.6f}"


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    activation: str = "gelu"
    power: float = 2.0


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd 必须能被 n_head 整除")
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.out = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.out.residual_init = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        shape = (bsz, seq_len, self.n_head, channels // self.n_head)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        return self.out(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig, raw_power: Optional[nn.Parameter] = None) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        if cfg.activation == "gelu":
            self.act = nn.GELU()
        elif cfg.activation == "relu":
            self.act = nn.ReLU()
        elif cfg.activation == "odd_power":
            self.act = OddPower(cfg.power, raw_power=raw_power)
        else:
            raise ValueError(f"未知激活函数：{cfg.activation}")
        self.out = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.out.residual_init = True  # type: ignore[attr-defined]
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.out(self.act(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, raw_power: Optional[nn.Parameter] = None) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=False)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=False)
        self.mlp = MLP(cfg, raw_power=raw_power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class CharGPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # 整个模型共享唯一一个可学习 n；各 MLP 持有同一个 raw_power 参数。
        self.raw_power = (nn.Parameter(torch.tensor(math.log(math.expm1(cfg.power))))
                          if cfg.activation == "odd_power" else None)
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            Block(cfg, raw_power=self.raw_power) for _ in range(cfg.n_layer)
        ])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def learned_power(self) -> Optional[float]:
        if self.raw_power is None:
            return None
        return float(F.softplus(self.raw_power).item())

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "residual_init", False):
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = idx.shape
        if seq_len > self.cfg.block_size:
            raise ValueError("输入长度超过 block_size")
        pos = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def learning_rate(it: int, args: argparse.Namespace) -> float:
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    ratio = min(1.0, (it - args.warmup_iters) / (args.max_iters - args.warmup_iters))
    cosine = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return args.min_lr + cosine * (args.lr - args.min_lr)


def get_batch(
    data: np.ndarray, block_size: int, batch_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i:i + block_size] for i in starts]).astype(np.int64)
    y = np.stack([data[i + 1:i + block_size + 1] for i in starts]).astype(np.int64)
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    datasets: Dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    autocast_ctx,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    result = {}
    for split, data in datasets.items():
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(data, args.block_size, args.batch_size, device)
            with autocast_ctx:
                _, loss = model(x, y)
            losses.append(float(loss))
        result[split] = float(np.mean(losses))
    if was_training:
        model.train()
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_odd_power() -> None:
    x = torch.tensor([-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0], requires_grad=True)
    # 覆盖 n<1，确认没有把幂次错误地限制在 1 以上。
    for initial_power in (0.5, 1.5, 2.0, 3.0):
        act = OddPower(initial_power)
        power = act.power().item()
        torch.testing.assert_close(torch.tensor(power), torch.tensor(initial_power))
        y = act(x)
        expected = torch.where(x >= 0, x.pow(power), -(-x).pow(power))
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(act(-x.detach()), -y.detach())
        grad, = torch.autograd.grad(y.sum(), x, retain_graph=True)
        expected_grad = power * x.detach().abs().pow(power - 1.0)
        nonzero = x.detach() != 0
        torch.testing.assert_close(grad[nonzero], expected_grad[nonzero])
        # n<1 时原点数学导数发散；实现对原点做数值保护，因此不在这里断言导数。
        power_grad, = torch.autograd.grad(y.sum(), act.raw_power, retain_graph=True)
        if not torch.isfinite(power_grad) or power_grad.abs() == 0:
            raise RuntimeError("可学习幂次没有收到有效梯度")
    print("OddPower 数值、奇对称性、输入梯度及 n 的梯度测试通过（含 n<1）")


def smoke_test(device: torch.device) -> None:
    test_odd_power()
    cfg = GPTConfig(block_size=32, vocab_size=65, n_layer=2, n_head=4,
                    n_embd=64, activation="odd_power", power=2.0)
    model = CharGPT(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size), device=device)
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
           if device.type == "cuda" else nullcontext())
    with ctx:
        _, loss = model(x, y)
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError("冒烟测试产生了无效 loss")
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"{name} 的梯度无效")
    if model.raw_power is None or model.raw_power.grad is None:
        raise RuntimeError("共享可学习参数 n 没有参与反向传播")
    print(f"模型前向与反向冒烟测试通过：device={device}, loss={loss.item():.4f}, "
          f"n={model.learned_power():.4f}, n_grad={model.raw_power.grad.item():.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-root", type=Path, default=HERE / "runs")
    parser.add_argument("--activation", choices=["gelu", "relu", "odd_power"], default="gelu")
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-iters", type=int, default=3000)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但 torch.cuda.is_available() 为 False")
    if args.smoke_test:
        smoke_test(device)
        return
    if not args.data.is_file():
        raise FileNotFoundError(f"找不到数据集：{args.data}")
    if args.max_iters <= args.warmup_iters:
        raise ValueError("max_iters 必须大于 warmup_iters")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    text = args.data.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {char: i for i, char in enumerate(chars)}
    tokens = np.array([stoi[char] for char in text], dtype=np.uint16)
    split = int(0.9 * len(tokens))
    datasets = {"train": tokens[:split], "val": tokens[split:]}
    cfg = GPTConfig(
        block_size=args.block_size,
        vocab_size=len(chars),
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        activation=args.activation,
        power=args.power,
    )
    model = CharGPT(cfg).to(device)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.99),
        fused=device.type == "cuda",
    )

    run_name = args.run_name or (
        f"odd_power_learnable_init{args.power:g}"
        if args.activation == "odd_power" else args.activation
    )
    out_dir = args.output_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    autocast_ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if device.type == "cuda" else nullcontext())
    dtype = "bfloat16" if device.type == "cuda" else "float32"
    train_config = {key: value for key, value in vars(args).items()
                    if key not in {"data", "output_root"}}
    train_config.update({"data": str(args.data.resolve()),
                         "output_root": str(args.output_root.resolve())})
    metadata = {
        "model": asdict(cfg),
        "train": train_config,
        "power_is_learnable": args.activation == "odd_power",
        "power_is_shared_across_mlp": args.activation == "odd_power",
        "resolved_device": str(device),
        "dtype": dtype,
        "torch_version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "data_sha256": sha256(args.data),
        "characters": len(text),
        "vocab_size": len(chars),
        "train_tokens": len(datasets["train"]),
        "val_tokens": len(datasets["val"]),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (out_dir / "config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "vocab.json").write_text(
        json.dumps(chars, ensure_ascii=False), encoding="utf-8"
    )

    tokens_per_iter = args.batch_size * args.grad_accum * args.block_size
    print(json.dumps({key: metadata[key] for key in (
        "resolved_device", "device_name", "torch_version", "parameters",
        "characters", "vocab_size")}, ensure_ascii=False))
    print(f"run={run_name} activation={args.activation} initial_power={args.power:g} "
          f"tokens/iter={tokens_per_iter}")

    best_val = float("inf")
    best_iter = 0
    best_power = model.learned_power()
    last_losses = {"train": float("nan"), "val": float("nan")}
    start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (out_dir / "log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "iter", "train_loss", "val_loss", "lr", "learned_power",
            "tokens_seen", "elapsed_s"
        ])
        writer.writeheader()
        for it in range(args.max_iters + 1):
            lr = learning_rate(it, args)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if it % args.eval_interval == 0 or it == args.max_iters:
                last_losses = evaluate(model, datasets, args, device, autocast_ctx)
                current_power = model.learned_power()
                row = {
                    "iter": it, "train_loss": last_losses["train"],
                    "val_loss": last_losses["val"], "lr": lr,
                    "learned_power": current_power,
                    "tokens_seen": it * tokens_per_iter,
                    "elapsed_s": time.time() - start_time,
                }
                writer.writerow(row)
                handle.flush()
                power_text = f" | n {current_power:.6f}" if current_power is not None else ""
                print(f"iter {it:4d} | train {last_losses['train']:.6f} | "
                      f"val {last_losses['val']:.6f}{power_text} | lr {lr:.3e} | "
                      f"{row['elapsed_s']:.1f}s", flush=True)
                if last_losses["val"] < best_val:
                    best_val = last_losses["val"]
                    best_iter = it
                    best_power = current_power
                    torch.save({
                        "model": model.state_dict(), "model_config": asdict(cfg),
                        "iter": it, "val_loss": best_val, "learned_power": best_power,
                    }, out_dir / "best.pt")
                if it == args.max_iters:
                    break

            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                x, y = get_batch(datasets["train"], args.block_size, args.batch_size, device)
                with autocast_ctx:
                    _, loss = model(x, y)
                    scaled_loss = loss / args.grad_accum
                if not torch.isfinite(loss):
                    raise RuntimeError(f"iter {it} 出现非有限 loss：{loss}")
                scaled_loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

    elapsed = time.time() - start_time
    result = {
        "run_name": run_name,
        "activation": args.activation,
        "initial_power": args.power if args.activation == "odd_power" else None,
        "best_learned_power": best_power,
        "final_learned_power": model.learned_power(),
        "seed": args.seed,
        "parameters": metadata["parameters"],
        "max_iters": args.max_iters,
        "tokens_seen": args.max_iters * tokens_per_iter,
        "best_iter": best_iter,
        "best_val_loss": best_val,
        "final_train_loss": last_losses["train"],
        "final_val_loss": last_losses["val"],
        "elapsed_s": elapsed,
        "max_gpu_memory_mb": (torch.cuda.max_memory_allocated() / 1024 ** 2
                              if device.type == "cuda" else 0.0),
        "checkpoint": str((out_dir / "best.pt").resolve()),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
