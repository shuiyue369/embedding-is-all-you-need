import math
import torch
import torch.nn.functional as F
from mm26_sparsewidth import SparseBlock, SparseWidthLM


def initial_logit_check():
    print("== initial logits ==")
    for s in (1, 2, 4):
        torch.manual_seed(1000 + s)
        m = SparseWidthLM(vocab=6400, d=512, n_stream=s, n_blocks=1).eval()
        g = torch.Generator().manual_seed(77)
        ids = torch.randint(0, 6400, (2, 17), generator=g)
        targets = torch.randint(0, 6400, (2, 16), generator=g)
        with torch.no_grad():
            original = m.logit_scale
            values = []
            for name, scale in (("default", original), ("1/S", 1.0 / s)):
                m.logit_scale = scale
                out = m(ids[:, :-1]).float()
                ce = F.cross_entropy(out.reshape(-1, 6400), targets.reshape(-1)).item()
                diag = torch.gather(out, -1, ids[:, :-1].unsqueeze(-1)).mean().item()
                values.append(f"{name}: CE={ce:.4f}, input-token logit={diag:.4f}")
            print(f"S={s} scale={original:.6f} " + " | ".join(values))


def nonzero_block_check():
    print("== randomized residual projections ==")
    torch.manual_seed(0)
    blk = SparseBlock(d=64, n_heads=4, n_kv=2, hd=16, inter=128).double()
    with torch.no_grad():
        blk.Wo.weight.normal_(0, 0.02)
        blk.down_proj.weight.normal_(0, 0.02)
    x = torch.randn(2, 4, 16, 64, dtype=torch.float64, requires_grad=True)
    y = blk(x)
    ys = torch.stack([blk(x[:, i:i+1])[:, 0] for i in range(4)], dim=1)
    print("parallel/sequential max diff:", (y - ys).abs().max().item())
    loss = (y ** 2).sum()
    loss.backward()
    print("Wq grad max:", blk.Wq.weight.grad.abs().max().item())
    print("gate grad max:", blk.gate_proj.weight.grad.abs().max().item())


def flash_check():
    print("== SDPA flash-only ==")
    if not torch.cuda.is_available():
        print("CUDA unavailable")
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(2, 4, 8, 32, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for name, args in (
        ("5D", (q, k, v)),
        ("4D", (q.reshape(8, 8, 32, 64), k.reshape(8, 8, 32, 64), v.reshape(8, 8, 32, 64))),
    ):
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(*args, is_causal=True)
            torch.cuda.synchronize()
            print(name, "PASS", tuple(out.shape))
        except Exception as exc:
            print(name, "FAIL", str(exc).splitlines()[0])


if __name__ == "__main__":
    initial_logit_check()
    nonzero_block_check()
    flash_check()
