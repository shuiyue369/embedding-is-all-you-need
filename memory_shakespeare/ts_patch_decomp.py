"""Where does the common template come from: M1 -> pre-GELU -> post-GELU -> pooling."""
import math
import torch
import torch.nn.functional as F
from ts_patch import Cfg, Model

dev = 'cuda'
cfg = Cfg()
cfg.qk_init = 0.1
txt = open('data/tinyshakespeare/input.txt', encoding='utf-8').read()
chars = sorted(set(txt))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
va = data[int(0.9 * len(data)):]


def batch(gen, n=4, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    return torch.stack([va[i:i + block] for i in ix]).to(dev)


def report(name, tok):
    # tok: [N, P, D] samples x positions x dims
    N, P, D = tok.shape
    a = F.normalize(tok, dim=-1)
    raw = (a @ a.transpose(1, 2)).mean().item()
    mu = tok.mean(1, keepdim=True)
    common = (mu.pow(2).sum(-1).mean() / tok.pow(2).sum(-1).mean()).item()
    c = tok - mu
    cn = F.normalize(c, dim=-1)
    cen = (cn @ cn.transpose(1, 2)).mean().item()
    flat = c.reshape(-1, D)
    cov = (flat.T @ flat) / flat.shape[0]
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    pr = (ev.sum() ** 2 / (ev ** 2).sum()).item()
    rms = c.pow(2).mean().sqrt().item()
    print('  %-22s raw %+.3f | common %.3f | centered %+.3f | rank %.1f | spec RMS %.4f'
          % (name, raw, common, cen, pr, rms))


def stages(m, gen):
    mm = m.mem
    # 1) M1 windows: 289 windows x (C*13*13) but per channel -> [C, 289, 169]
    p1 = F.unfold(mm.M1.unsqueeze(1), kernel_size=cfg.n, stride=cfg.stride)  # [C,169,289]
    w = p1.transpose(1, 2)                                                   # [C,289,169]
    report('M1 windows', w.reshape(-1, 289, 169))
    x = batch(gen)
    with torch.no_grad():
        u = m.tok(x) + m.pos(torch.arange(64, device=dev))[None]
        u = u + m.eta_attn * m.attn(m.ln_attn(u))
        B, T, _ = u.shape
        S = B * T
        zz = F.normalize(m.ln_mem(u).reshape(S, cfg.N), dim=1)
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-8)
        f = torch.einsum('sk,ckp->scp', zz, p1) / m1n[None] * mm.temp1[None, :, None]
        f = f.reshape(S * cfg.C, 289, 1)
        report('pre-GELU f', f.squeeze(-1).unsqueeze(-1))
        h0 = F.gelu(f.reshape(S, cfg.C, 17, 17))
        report('post-GELU h0', h0.reshape(S * cfg.C, 289, 1).squeeze(-1).unsqueeze(-1))
        mixed = F.gelu(m.patch.mix(h0))                                          # [S,48,17,17]
        report('mixed pre-pool', mixed.reshape(S, 48, 289).transpose(1, 2))
        pooled = F.adaptive_avg_pool2d(mixed, (4, 4)).flatten(2).transpose(1, 2)
        report('pooled 4x4', pooled)
        hp = F.adaptive_avg_pool2d(h0, (4, 4)).reshape(S, cfg.C, 16).transpose(1, 2)
        report('pooled h0 (5-d)', hp)


for tag, ck in (('init', None), ('trained qk0.1', 'patchqk_s1337_best.pt')):
    cfg.qk_init = 0.1
    torch.manual_seed(1337)
    m = Model(cfg, 'on').to(dev)
    if ck:
        m.load_state_dict(torch.load('runs_ts_patch/' + ck, map_location='cpu',
                                     weights_only=False)['model'])
    m.eval()
    print('== %s' % tag)
    stages(m, torch.Generator().manual_seed(2024))
    with torch.no_grad():
        p1 = F.unfold(m.mem.M1.unsqueeze(1), kernel_size=cfg.n, stride=cfg.stride)
        kn = p1.pow(2).sum(1).sqrt()
    print('  M1 window norms: mean %.3f std %.3f min %.3f max %.3f'
          % (kn.mean(), kn.std(), kn.min(), kn.max()))
