"""Shuffle test: does the model actually use which attention map belongs to which token?"""
import math
import torch
import torch.nn.functional as F
from ts_patch import Cfg, Model

dev = 'cuda'
cfg = Cfg()
cfg.qk_init = 0.1
cfg.qk_center = True
txt = open('data/tinyshakespeare/input.txt', encoding='utf-8').read()
chars = sorted(set(txt))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
va = data[int(0.9 * len(data)):]


def batch(gen, n=12, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    x = torch.stack([va[i:i + block] for i in ix]).to(dev)
    y = torch.stack([va[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


def patched_forward(pb, mode, perm_holder):
    def fwd(h0, return_attn=False):
        S, C, s, _ = h0.shape
        x = F.gelu(pb.mix(h0))
        x = F.adaptive_avg_pool2d(x, (4, 4))
        z = x.flatten(2).transpose(1, 2) + pb.emb[None]
        zn = pb.ln1(z)
        if pb.qk_center:
            znc = zn - zn.mean(1, keepdim=True)
            znc = F.normalize(znc, dim=-1) * math.sqrt(pb.cfg.patch_dim)
            qk = pb.qkv(znc)[..., :2 * pb.h * pb.hd]
            vv = pb.qkv(zn)[..., 2 * pb.h * pb.hd:]
            qkv = torch.cat([qk, vv], -1)
        else:
            qkv = pb.qkv(zn)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(S, -1, pb.h, pb.hd).transpose(1, 2)
        k = k.view(S, -1, pb.h, pb.hd).transpose(1, 2)
        v = v.view(S, -1, pb.h, pb.hd).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(pb.hd), dim=-1)
        if mode == 'uniform':
            att = torch.full_like(att, 1.0 / att.shape[-1])
        elif mode == 'shuffle':
            if perm_holder[0] is None:
                p = torch.randperm(S, device=att.device)
            else:
                p = perm_holder[0]
            att = att[p]
        o = (att @ v).transpose(1, 2).reshape(S, -1, pb.h * pb.hd)
        z1 = z + pb.proj(o)
        y = pb.out(pb.ln2(z1)).transpose(1, 2).reshape(S, C, 4, 4)
        return F.interpolate(y, size=(s, s), mode='bilinear', align_corners=False)
    return fwd


def val(m, mode, seed=2024, n=20):
    orig = m.patch.forward
    m.patch.forward = patched_forward(m.patch, mode, [None])
    gen = torch.Generator().manual_seed(seed)
    tot = 0.0
    with torch.no_grad():
        for _ in range(n):
            x, y = batch(gen)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = m(x)
            tot += F.cross_entropy(lg.float().reshape(-1, 65), y.reshape(-1)).item()
    m.patch.forward = orig
    return tot / n


import sys
center = (len(sys.argv) < 2 or sys.argv[1] != 'uncentered')
cfg.qk_center = center
tag = 'ctr2' if center else 'qk'
for seed in (1337, 1338, 1339):
    torch.manual_seed(1337)
    m = Model(cfg, 'on').to(dev)
    m.load_state_dict(torch.load('runs_ts_patch/patch%s_s%d_best.pt' % (tag, seed),
                                 map_location='cpu', weights_only=False)['model'])
    m.eval()
    vn = val(m, 'normal')
    vu = val(m, 'uniform')
    vs = val(m, 'shuffle')
    print('%s s%d normal %.4f | uniform %.4f (%+.4f) | shuffled %.4f (%+.4f)'
          % (tag, seed, vn, vu, vu - vn, vs, vs - vn))
