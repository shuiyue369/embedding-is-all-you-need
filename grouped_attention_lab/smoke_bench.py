import time, json, torch, sys
sys.path.insert(0, r"C:\Users\34318\Desktop\embedding is all you need\grouped_attention_lab")
from model import GPT, build_layer_types

torch.manual_seed(0)
dev = "cuda"
torch.set_float32_matmul_precision("high")

def check(name, **kw):
    m = GPT(vocab_size=65, d_model=128, n_layer=6, n_head=4, seq_len=40, **kw).to(dev).eval()
    x = torch.randint(0, 65, (2, 40), device=dev)
    y = torch.randint(0, 65, (2, 40), device=dev)
    with torch.no_grad():
        _, loss = m(x, y)
        # causality check: change the last token, earlier logits must not move
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 65
        l1, _ = m(x); l2, _ = m(x2)
        leak = (l1[:, :-1] - l2[:, :-1]).abs().max().item()
    print(f"{name:22s} params={m.num_params():8d} loss={loss.item():.4f} future_leak={leak:.2e} pairsT40={m.attention_pairs(40)}")
    return m

for name, kw in [
    ("full", dict(layer_types=build_layer_types(6, "full"))),
    ("gha_w2", dict(layer_types=build_layer_types(6, "gha"), group_size=5, local_groups=2)),
    ("gha_w1", dict(layer_types=build_layer_types(6, "gha"), group_size=5, local_groups=1)),
    ("gha_w3", dict(layer_types=build_layer_types(6, "gha"), group_size=5, local_groups=3)),
    ("gha_coarse", dict(layer_types=build_layer_types(6, "gha"), group_size=5, local_groups=0)),
    ("alternate", dict(layer_types=build_layer_types(6, "alternate"), group_size=5, local_groups=2)),
]:
    check(name, **kw)

# ---- speed benchmark at seq 640 ----
B, T = 16, 640
x = torch.randint(0, 65, (B, T), device=dev)
y = torch.randint(0, 65, (B, T), device=dev)

def bench(tag, layer_types, amp, iters=15):
    torch.manual_seed(0)
    m = GPT(65, 128, 6, 4, seq_len=T, layer_types=layer_types, group_size=5, local_groups=2).to(dev)
    opt = m.configure_optimizers(1e-3, 0.01)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            _, loss = m(x, y)
        loss.backward()
        opt.step()
    for _ in range(4): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters): step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    mem = torch.cuda.max_memory_allocated() / 2**20
    print(f"{tag:12s} amp={amp} {dt*1000:8.2f} ms/step  {B*T/dt:10.0f} tok/s  peak={mem:7.0f} MiB  flops/tok={m.flops_per_token(T):.0f}")

for amp in (False, True):
    for tag, lt in [("full", build_layer_types(6, "full")), ("gha_w2", build_layer_types(6, "gha"))]:
        bench(tag, lt, amp)
