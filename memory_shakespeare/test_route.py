"""Unit tests for the routed sparse memory (tests 1-4)."""
import torch

import model50 as M

dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def cfg_of(**kw):
    return type('C', (M.ConfigBase,), dict(kw))()


SMALL = dict(n=4, m=8, stride1=1, stride2=1, n_channel=2,
             latent_hidden=4, cos_scan=True)


def test1_dense_sparse_equivalence():
    torch.manual_seed(0)
    dense = M.ConvMemory50(cfg_of(**SMALL)).to(dev)
    routed = M.ConvMemory50(cfg_of(route=True, route_k=2, **SMALL)).to(dev)
    routed.load_state_dict(dense.state_dict(), strict=False)
    z = torch.randn(2, 3, 16, device=dev)
    with torch.no_grad():
        ref = dense(z, chunk_size=8).reshape(6, 16)
        codes = z.reshape(6, 16)
        s = dense.s
        ps = torch.arange(s, device=dev).repeat_interleave(s)
        qs = torch.arange(s, device=dev).repeat(s)
        p = ps[None].expand(6, s * s).contiguous()
        q = qs[None].expand(6, s * s).contiguous()
        gate = torch.ones(6, s * s, device=dev)
        out = routed._chunk_routed(codes, p, q, gate, routed._norm_m2())
    err = (ref - out).abs().max().item()
    print('test1 dense-vs-sparse max_abs_error = %.3e  [%s]' % (err, 'PASS' if err < 1e-5 else 'FAIL'))
    return err < 1e-5


def test2_gradient_sparsity():
    torch.manual_seed(1)
    mem = M.ConvMemory50(cfg_of(route=True, route_k=2, **SMALL)).to(dev)
    z2 = torch.randn(3, 16, device=dev)
    mem(z2.reshape(1, 3, 16), chunk_size=3).sum().backward()
    with torch.no_grad():
        p, q, gate, _, _ = mem._route(z2)
        s, n, m = mem.s, mem.n, mem.m
        sh = torch.full((3, 1), s // 2, device=dev, dtype=p.dtype)
        pg = torch.cat([p, sh], 1)
        qg = torch.cat([q, sh], 1)
        cover = torch.zeros(m, m, dtype=torch.bool)
        for t in range(3):
            for v in range(pg.shape[1]):
                a, b = int(pg[t, v]), int(qg[t, v])
                cover[a:a + n, b:b + n] = True
        g1 = mem.M1.grad.abs().sum(0)
        leak1 = g1[~cover].max().item()
        g2 = mem.M2.grad.abs().sum(0)
        leak2 = g2[~cover].max().item()
        rg = mem.router_row.weight.grad.abs().sum().item() + mem.router_col.weight.grad.abs().sum().item()
    ok = leak1 == 0.0 and leak2 == 0.0 and rg > 0
    print('test2 leak_M1 %.3e | leak_M2 %.3e | router grad %.3e  [%s]'
          % (leak1, leak2, rg, 'PASS' if ok else 'FAIL'))
    return ok


def test3_eval_batch_independence():
    torch.manual_seed(2)
    mem = M.ConvMemory50(cfg_of(route=True, route_k=2, **SMALL)).to(dev).eval()
    x = torch.randn(1, 1, 16, device=dev)
    other = torch.randn(1, 4, 16, device=dev)
    with torch.no_grad():
        a = mem(x, chunk_size=1)
        b = mem(torch.cat([other, x], 1), chunk_size=5)[:, -1:]
    err = (a - b).abs().max().item()
    print('test3 eval batch independence max_abs_error = %.3e  [%s]' % (err, 'PASS' if err < 1e-6 else 'FAIL'))
    return err < 1e-6


def test4_init_parity():
    torch.manual_seed(7)
    base = M.MemoryGPT50(M.ConfigWide2())
    rc = type('R', (M.ConfigWide2,), dict(route=True, route_k=2))
    torch.manual_seed(7)
    routed = M.MemoryGPT50(rc())
    sb, sr = dict(base.named_parameters()), dict(routed.named_parameters())
    bad = [k for k in sb if k in sr and not torch.equal(sb[k], sr[k])]
    extra = [k for k in sr if k not in sb]
    ok = len(bad) == 0
    print('test4 init parity: mismatched %d %s | new %d %s  [%s]'
          % (len(bad), bad[:2], len(extra), extra[:2], 'PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    res = [test1_dense_sparse_equivalence(), test2_gradient_sparsity(),
           test3_eval_batch_independence(), test4_init_parity()]
    print('ALL PASS' if all(res) else 'SOME FAILED')
