"""Train one config on char-level tiny-shakespeare and dump a JSON record."""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from model import GPT
from data import load_tiny_shakespeare

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "input.txt")

ARCHS = {
    # name: (arch, share_slot, slot_mlp, mlp_hidden)
    "std":          ("std",   False, False, 2048),
    "axial_split":  ("axial", False, False, 2048),
    "axial_shared": ("axial", True,  False, 2048),
    "axial_lean":   ("axial", True,  True,  512),
    # parameter-matched standard baselines (h chosen so total params match)
    "std_h1152":    ("std",   False, False, 1152),   # ~9.08M == axial_shared
    "std_h1346":    ("std",   False, False, 1346),   # ~9.87M == axial_split
}


def get_batch(data, B, T, gen, device):
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + T] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def eval_full(model, data, T, device, batch=64):
    model.eval()
    xs, ys = [], []
    starts = list(range(0, len(data) - T - 1, T))
    tot_loss, tot_n = 0.0, 0
    for i in starts:
        xs.append(data[i:i + T])
        ys.append(data[i + 1:i + 1 + T])
        if len(xs) == batch:
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            n = y.numel()
            tot_loss += loss.item() * n
            tot_n += n
            xs, ys = [], []
    if xs:
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        tot_loss += loss.item() * y.numel()
        tot_n += y.numel()
    model.train()
    return tot_loss / tot_n


@torch.no_grad()
def sample(model, stoi, itos, device, n=200, temp=0.8, top_k=50, prompt="\n"):
    model.eval()
    idx = torch.tensor([[stoi[c] for c in prompt]], device=device)
    for _ in range(n):
        logits = model(idx[:, -model.pos_emb.num_embeddings:])[:, -1, :]
        logits = logits / temp
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
    model.train()
    return "".join(itos[i] for i in idx[0].tolist())


def lr_at(step, total, warmup, peak, minimum):
    if step < warmup:
        return peak * (step + 1) / warmup
    if step > total:
        return minimum
    r = (step - warmup) / max(1, total - warmup)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="std", choices=list(ARCHS))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-slot", type=int, default=4)
    ap.add_argument("--mlp-hidden", type=int, default=None)
    ap.add_argument("--save-ckpt", action="store_true",
                    help="also write the .pt state dict (default: no, JSON only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_data, val_data, chars, stoi = load_tiny_shakespeare(DATA)
    itos = {i: c for c, i in stoi.items()}
    V = len(chars)

    arch, share_slot, slot_mlp, mlp_hidden = ARCHS[args.arch]
    if args.mlp_hidden is not None:
        mlp_hidden = args.mlp_hidden
    model = GPT(V, args.block, d_model=512, n_layer=args.n_layer, n_head=4,
                arch=arch, mlp_hidden=mlp_hidden, n_slot=args.n_slot,
                share_slot=share_slot, slot_mlp=slot_mlp).to(dev)

    n_all = sum(p.numel() for p in model.parameters())
    n_emb = model.tok_emb.weight.numel() + model.pos_emb.weight.numel()
    decay, nodecay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else nodecay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    gen = torch.Generator().manual_seed(args.seed + 991)
    tokens_per_step = args.batch * args.block
    curve = []
    t0 = time.time()
    last = t0
    run_loss = None

    model.train()
    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data, args.batch, args.block, gen, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()

        if step % 50 == 0:
            now = time.time()
            dt = now - last
            last = now
            print(f"[{args.arch}{args.tag} s{args.seed}] step {step:5d}/{args.steps} "
                  f"loss {run_loss:.4f} lr {lr:.2e} gnorm {gn.item():.2f} "
                  f"{50/dt:.2f} it/s {tokens_per_step*50/dt/1e3:.1f} ktok/s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vl = eval_full(model, val_data, args.block, dev)
            curve.append({"step": step, "val_loss": vl,
                          "train_loss": run_loss, "elapsed_s": time.time() - t0})
            print(f"   >>> step {step} val_loss {vl:.4f} ({vl/math.log(2):.4f} bpc) "
                  f"elapsed {time.time()-t0:.1f}s", flush=True)

    wall = time.time() - t0
    txt = sample(model, stoi, itos, dev, n=300)
    rec = {
        "arch": args.arch, "seed": args.seed, "steps": args.steps,
        "batch": args.batch, "block": args.block, "lr": args.lr,
        "n_layer": args.n_layer, "d_model": 512, "n_slot": args.n_slot,
        "params_total": n_all, "params_no_emb": n_all - n_emb,
        "wall_s": wall,
        "tokens_seen": tokens_per_step * args.steps,
        "tok_per_s": tokens_per_step * args.steps / wall,
        "step_time_ms": 1000 * wall / args.steps,
        "final_val_loss": curve[-1]["val_loss"],
        "best_val_loss": min(c["val_loss"] for c in curve),
        "curve": curve,
        "sample": txt,
    }
    out = args.out or os.path.join(HERE, "results",
                                   f"{args.arch}{args.tag}_s{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    if args.save_ckpt:                      # off by default: JSON only
        ckpt = out.replace(".json", ".pt")
        torch.save({"model": model.state_dict(),
                    "cfg": {k: v for k, v in vars(args).items()},
                    "n_params": n_all, "final_val_loss": rec["final_val_loss"]}, ckpt)
        rec["ckpt"] = ckpt
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    print(f"wrote {out}")
    print(f"params={n_all/1e6:.2f}M no_emb={(n_all-n_emb)/1e6:.2f}M "
          f"final_val={rec['final_val_loss']:.4f} wall={wall:.1f}s "
          f"tok/s={rec['tok_per_s']/1e3:.1f}k")


if __name__ == "__main__":
    main()