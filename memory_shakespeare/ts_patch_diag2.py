"""Zero-training re-check of the patch branch: QK scale, gradients, patch similarity."""
import math
import torch
import torch.nn.functional as F

from ts_patch import Cfg, Model

dev = 'cuda'
cfg = Cfg()
txt = open('data/tinyshakespeare/input.txt', encoding='utf-8').read()
chars = sorted(set(txt))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
va = data[int(0.9 * len(data)):]


def batch(gen, n=6, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    x = torch.stack([va[i:i + block] for i in ix]).to(dev)
    y = torch.stack([va[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


def build(seed=1337):
    torch.manual_seed(seed)
    return Model(cfg, 'on').to(dev)


def attention_stats(m, seed=2024, nb=4):
    m.eval()
    gen = torch.Generator().manual_seed(seed)
    ents, diags, vars_, logit_std = [], [], [], []
    with torch.no_grad():
        for _ in range(nb):
            x, y = batch(gen)
            lg, att = m(x, return_attn=True)
            atts = att.float()
            ents.append((-(atts.clamp_min(1e-9).log() * atts).sum(-1) / math.log(16)).mean(0))
            diags.append(atts.diagonal(dim1=-2, dim2=-1).mean())
            vars_.append(atts.reshape(atts.shape[0], 2, -1).var(0).mean())
            # QK logit scale, recomputed the same way as forward
            h = m.mem.layer_h0 if hasattr(m.mem, 'layer_h0') else None
    return (torch.stack(ents).mean(0), float(torch.stack(diags).mean()),
            float(torch.stack(vars_).mean()))


def qk_logit_std(m):
    m.eval()
    gen = torch.Generator().manual_seed(2024)
    x, y = batch(gen, n=2)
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
        pb = m.patch
        xx = F.gelu(pb.mix(h0))
        xx = F.adaptive_avg_pool2d(xx, (4, 4))
        z0 = xx.flatten(2).transpose(1, 2) + pb.emb[None]
        qkv = pb.qkv(pb.ln1(z0))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(S, -1, pb.h, pb.hd).transpose(1, 2)
        k = k.view(S, -1, pb.h, pb.hd).transpose(1, 2)
        logits = q @ k.transpose(-2, -1) / math.sqrt(pb.hd)
        centered = logits - logits.mean(-1, keepdim=True)
        return float(logits.std()), float(centered.std())


def patch_similarity(m):
    m.eval()
    gen = torch.Generator().manual_seed(2024)
    x, y = batch(gen, n=2)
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
        pb = m.patch
        xx = F.gelu(pb.mix(h0))                       # [S,48,17,17]
        pre = xx.reshape(S, 48, -1).transpose(1, 2)   # [S,289,48]
        a = F.normalize(pre, dim=-1)
        sim_pre = (a @ a.transpose(1, 2)).mean((0, 1, 2))
        pooled = F.adaptive_avg_pool2d(xx, (4, 4)).flatten(2).transpose(1, 2)
        b = F.normalize(pooled, dim=-1)
        sim_post = (b @ b.transpose(1, 2)).mean((0, 1, 2))
        ln = F.normalize(pb.ln1(pooled), dim=-1)
        sim_ln = (ln @ ln.transpose(1, 2)).mean((0, 1, 2))
        return float(sim_pre), float(sim_post), float(sim_ln)


def grad_split(m):
    m.train()
    m.zero_grad()
    gen = torch.Generator().manual_seed(2024)
    x, y = batch(gen)
    lg = m(x)
    loss = F.cross_entropy(lg.reshape(-1, 65), y.reshape(-1))
    loss.backward()
    w = m.patch.qkv.weight.grad
    d = w.shape[0] // 3
    return (float(w[:d].norm()), float(w[d:2 * d].norm()), float(w[2 * d:].norm()))


def val_uniform(m, n=20):
    m.eval()
    gen = torch.Generator().manual_seed(2024)
    tot = 0.0
    orig = m.patch.forward
    def uniform_forward(h0, return_attn=False):
        S, C, s, _ = h0.shape
        x = F.gelu(m.patch.mix(h0))
        x = F.adaptive_avg_pool2d(x, (4, 4))
        z = x.flatten(2).transpose(1, 2) + m.patch.emb[None]
        v = m.patch.qkv(m.patch.ln1(z)).chunk(3, dim=-1)[2]
        v = v.view(S, -1, m.patch.h, m.patch.hd).transpose(1, 2)
        att = torch.full((S, m.patch.h, 16, 16), 1.0 / 16, device=v.device, dtype=v.dtype)
        o = (att @ v).transpose(1, 2).reshape(S, -1, m.patch.h * m.patch.hd)
        z1 = z + m.patch.proj(o)
        y = m.patch.out(m.patch.ln2(z1)).transpose(1, 2).reshape(S, C, 4, 4)
        return F.interpolate(y, size=(s, s), mode='bilinear', align_corners=False)
    with torch.no_grad():
        for _ in range(n):
            x, y = batch(gen)
            lg = m(x)
            tot += F.cross_entropy(lg.reshape(-1, 65), y.reshape(-1)).item()
    m.patch.forward = uniform_forward
    tot_u = 0.0
    with torch.no_grad():
        for _ in range(n):
            x, y = batch(gen)
            lg = m(x)
            tot_u += F.cross_entropy(lg.reshape(-1, 65), y.reshape(-1)).item()
    m.patch.forward = orig
    return tot / n, tot_u / n


for seed in (1337, 1338, 1339):
    init = build(seed)
    trained = build(seed)
    ck = torch.load('runs_ts_patch/patchon_s%d_best.pt' % seed, map_location='cpu',
                    weights_only=False)
    trained.load_state_dict(ck['model'])
    for tag, m in (('init', init), ('trained', trained)):
        e, dg, vr = attention_stats(m)
        s_raw, s_cen = qk_logit_std(m)
        sp, spo, sln = patch_similarity(m)
        e = [float(v) for v in e.reshape(-1)]
        print('s%d %-7s ent %.3f/%.3f diag %.4f var %.1e | QKlogit std %.4f (centered %.4f)'
              % (seed, tag, e[0], e[1] if len(e) > 1 else e[0], dg, vr, s_raw, s_cen))
        print('          patch cosine pre %.3f post %.3f ln %.3f' % (sp, spo, sln))
    gq, gk, gv = grad_split(trained)
    print('s%d trained grad |q| %.2e |k| %.2e |v| %.2e' % (seed, gq, gk, gv))
    # parameter displacement from init
    with torch.no_grad():
        d = (trained.patch.qkv.weight - init.patch.qkv.weight).norm()
        d0 = init.patch.qkv.weight.norm()
    print('s%d qkv ||dW||/||W0|| = %.3f' % (seed, float(d / d0)))
    vn, vu = val_uniform(trained)
    print('s%d val(normal) %.4f | val(uniform attn) %.4f | diff %+.4f' % (seed, vn, vu, vu - vn))
