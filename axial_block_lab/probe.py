"""Post-hoc look at what a trained axial model does: V-mixing, slot attention, samples."""
import glob, json, os, sys, math
import torch, torch.nn.functional as F
from model import GPT
from data import load_tiny_shakespeare

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ARCHS = {"std": ("std", False, False, 2048), "axial_split": ("axial", False, False, 2048),
         "axial_shared": ("axial", True, False, 2048), "axial_lean": ("axial", True, True, 512),
         "std_h1152": ("std", False, False, 1152), "std_h1346": ("std", False, False, 1346)}

def load(ckpt_path):
    c = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = c["cfg"]
    arch, share, smlp, hid = ARCHS[cfg["arch"]]
    m = GPT(65, cfg["block"], 512, cfg["n_layer"], 4, arch=arch, mlp_hidden=hid,
            n_slot=cfg["n_slot"], share_slot=share, slot_mlp=smlp).cuda()
    m.load_state_dict(c["model"])
    m.eval()
    return m, cfg, c

@torch.no_grad()
def mix_stats(m):
    out = []
    for i, blk in enumerate(m.blocks):
        M = blk.ctx_attn.mixv.detach().float().cpu()
        E = M - torch.eye(M.shape[0])
        off = M - torch.diag(torch.diag(M))
        out.append({"layer": i, "mixv": M.tolist(),
                    "norm_offdiag": off.norm().item(),
                    "norm_dev_from_I": E.norm().item(),
                    "diag_mean": torch.diag(M).mean().item(),
                    "offdiag_absmax": off.abs().max().item()})
    return out

@torch.no_grad()
def slot_probs(m, x):
    """average slot-attention distribution in layer 0 (are blocks actually talking?)"""
    blk = m.blocks[0]
    h = blk.ln1(x)
    q, k, v = blk.slot_attn.qkv(h).chunk(3, dim=-1)
    sc = torch.matmul(q, k.transpose(-1, -2)) * blk.slot_attn.scale
    a = torch.softmax(sc, dim=-1)
    return a.mean(dim=(0, 1)).float().cpu()      # (S,S) averaged over tokens

@torch.no_grad()
def gen(m, stoi, itos, n=400, temp=0.8, top_k=50, prompt="\n"):
    idx = torch.tensor([[stoi[c] for c in prompt]], device="cuda")
    for _ in range(n):
        logits = m(idx[:, -m.pos_emb.num_embeddings:])[:, -1, :] / temp
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
    return "".join(itos[i] for i in idx[0].tolist())

def main():
    torch.manual_seed(0)
    _, val, chars, stoi = load_tiny_shakespeare(os.path.join(ROOT, "input.txt"))
    itos = {i: c for c, i in stoi.items()}
    x = val[:32 * 256].reshape(32, 256).cuda()
    for p in sorted(glob.glob(os.path.join(HERE, "results", "*_s1234.pt"))):
        m, cfg, c = load(p)
        print(f"\n=== {os.path.basename(p)}  params={c['n_params']/1e6:.2f}M "
              f"val={c['final_val_loss']:.4f} ===")
        if m.arch == "axial":
            xa = m.tok_emb(x) + m.pos_emb(torch.arange(x.shape[1], device="cuda"))[None]
            xa = xa.reshape(32, 256, 4, 128)
            for s in mix_stats(m):
                print(f" layer{s['layer']}: ||offdiag(M)||={s['norm_offdiag']:.3f} "
                      f"||M-I||={s['norm_dev_from_I']:.3f} diag_mean={s['diag_mean']:.3f} "
                      f"max|offdiag|={s['offdiag_absmax']:.3f}")
            print(" layer0 slot->slot attention (row = query block):")
            A = slot_probs(m, xa)
            for r in range(A.shape[0]):
                print("   " + " ".join(f"{v:.3f}" for v in A[r].tolist()))
        txt = gen(m, stoi, itos, n=300)
        print(" sample: " + repr(txt[:300]))

if __name__ == "__main__":
    main()
