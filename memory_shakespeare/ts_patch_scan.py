"""Zero-training scan: patch diversity at 4x4 / 8x8 / 17x17 pooling."""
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


def feats(m, gen):
    x = batch(gen)
    with torch.no_grad():
        u = m.tok(x) + m.pos(torch.arange(64, device=dev))[None]
        u = u + m.eta_attn * m.attn(m.ln_attn(u))
        B, T, _ = u.shape
        S = B * T
        mm = m.mem
        zz = F.normalize(m.ln_mem(u).reshape(S, cfg.N), dim=1)
        p1 = F.unfold(mm.M1.unsqueeze(1), kernel_size=cfg.n, stride=cfg.stride)
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-8)
        f = torch.einsum('sk,ckp->scp', zz, p1) / m1n[None] * mm.temp1[None, :, None]
        h0 = F.gelu(f).reshape(S, cfg.C, 17, 17)
        return F.gelu(m.patch.mix(h0))          # [S,48,17,17]


def metrics(x):
    # x: [S, D, h, w] -> tokens [S, D, P]
    S, D = x.shape[0], x.shape[1]
    P = x.shape[2] * x.shape[3]
    tok = x.reshape(S, D, P).transpose(1, 2)          # [S, P, D]
    a = F.normalize(tok, dim=-1)
    sim = (a @ a.transpose(1, 2)).mean((0, 1, 2))
    mu = tok.mean(1, keepdim=True)
    common = (mu.pow(2).sum(-1).mean()) / tok.pow(2).sum(-1).mean()
    c = F.normalize(tok - mu, dim=-1)
    sim_c = (c @ c.transpose(1, 2)).mean((0, 1, 2))
    cen = (tok - mu).reshape(-1, D)
    cov = (cen.T @ cen) / cen.shape[0]
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    pr = (ev.sum() ** 2 / (ev ** 2).sum()).item()
    rms_spec = cen.pow(2).mean().sqrt().item()
    return float(sim), float(sim_c), float(common), pr, rms_spec, P


for tag, run in (('init', None), ('trained-4x4(qk0.1)', 'patchqk_s1337_best.pt')):
    cfg.qk_init = 0.1
    torch.manual_seed(1337)
    m = Model(cfg, 'on').to(dev)
    if run:
        m.load_state_dict(torch.load('runs_ts_patch/' + run, map_location='cpu',
                                     weights_only=False)['model'])
    m.eval()
    gen = torch.Generator().manual_seed(2024)
    x = feats(m, gen)
    print('== %s' % tag)
    for size in (4, 8, 17):
        xp = F.adaptive_avg_pool2d(x, (size, size)) if size < 17 else x
        raw, cen, common, pr, rms, P = metrics(xp)
        print('  %2dx%-2d (%3d patches): cos %.3f | centered cos %.3f | common %.3f | eff-rank %.1f | spec RMS %.4f'
              % (size, size, P, raw, cen, common, pr, rms))
