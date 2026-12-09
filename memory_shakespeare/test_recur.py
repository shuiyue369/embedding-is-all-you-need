"""Unit tests for weight-shared recurrent memory (recur)."""
import torch
import model50 as M

dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def cfg_of(**kw):
    return type('C', (M.ConfigBase,), dict(kw))()


SMALL = dict(n=4, N=16, m=8, stride1=1, stride2=1, n_channel=2,
             latent_hidden=4, cos_scan=True, route=True, route_k=2,
             block_size=64)


def build(recur, seed=3):
    torch.manual_seed(seed)
    return M.MemoryGPT50(cfg_of(recur=recur, n_layer=1, d_attn=16, n_head=2,
                                 head_dim=8, **SMALL)).to(dev)


def test1_recur1_identity():
    a = build(1)
    b = build(1)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 50257, (1, 8), device=dev)
    with torch.no_grad():
        la = a(x)
        lb = b(x)
    err = (la - lb).abs().max().item()
    print('test1 recur=1 identity err %.2e  [%s]' % (err, 'PASS' if err < 1e-6 else 'FAIL'))
    return err < 1e-6


def test2_manual_expansion():
    m3 = build(3)
    m1 = build(1)
    m1.load_state_dict(m3.state_dict())
    x = torch.randint(0, 50257, (1, 6), device=dev)
    out = m3(x)
    loss = out.float().pow(2).sum()
    loss.backward()
    g3 = {k: v.grad.clone() for k, v in m3.named_parameters() if v.grad is not None}
    blk = m1.blocks[0]
    h = m1.token_embedding(x) + m1.position_embedding(torch.arange(6, device=dev))[None]
    u = h + m1.eta_attn * blk.attn(blk.ln_attn(h))
    z = u
    for _ in range(3):
        z = z + m1.eta_mem * blk.gamma * blk.memory(blk.ln_mem(z))
    logits = m1.ln_f(z) @ m1.token_embedding.weight.t()
    err = (logits - out).abs().max().item()
    logits.pow(2).sum().backward()
    gmax = max((g3[k] - v.grad).abs().max().item() for k, v in m1.named_parameters()
               if v.grad is not None and k in g3)
    ok = err < 1e-5 and gmax < 1e-4
    print('test2 manual expansion: out err %.2e grad err %.2e  [%s]' % (err, gmax, 'PASS' if ok else 'FAIL'))
    return ok


def test3_router_called_each_iteration():
    m = build(3)
    seen = []
    mem = m.blocks[0].memory
    orig = mem._route
    def hooked(codes):
        out = orig(codes)
        seen.append(out[0].detach().clone())
        return out
    mem._route = hooked
    x = torch.randint(0, 50257, (2, 12), device=dev)
    with torch.no_grad():
        m(x, chunk_size=99)
    calls = len(seen)
    differed = sum(1 for i in range(1, calls) if not torch.equal(seen[0], seen[i]))
    ok = calls == 3 and differed > 0
    print('test3 router calls %d, windows changed in %d later iterations  [%s]'
          % (calls, differed, 'PASS' if ok else 'FAIL'))
    return ok


def test4_gradients_through_all():
    m = build(3)
    # latent_out is zero-initialised by design; perturb it so latent_in can receive grad
    with torch.no_grad():
        for p in m.parameters():
            if p.shape[-2:] == (4, 4) or p.dim() == 4:
                p.add_(0.01 * torch.randn_like(p))
    x = torch.randint(0, 50257, (1, 6), device=dev)
    m(x).float().pow(2).sum().backward()
    mem = m.blocks[0].memory
    names = ['M1', 'M2', 'router_row', 'router_col', 'latent_in', 'latent_out']
    vals = []
    for nm in names:
        p = dict(mem.named_parameters())[nm + '.weight' if nm.startswith(('router', 'latent')) else nm]
        vals.append((nm, float(p.grad.abs().sum())))
    ok = all(v > 0 for _, v in vals)
    print('test4 grads ' + ' '.join('%s=%.2e' % (n, v) for n, v in vals) + '  [%s]'
          % ('PASS' if ok else 'FAIL'))
    return ok


def test5_eval_batch_independence():
    m = build(3)
    m.eval()
    x = torch.randint(0, 50257, (1, 1), device=dev)
    other = torch.randint(0, 50257, (1, 1), device=dev)
    with torch.no_grad():
        a = m(x)
        b = m(torch.cat([x, other], 0))[:1]
    err = (a - b).abs().max().item()
    print('test5 eval batch independence err %.2e  [%s]' % (err, 'PASS' if err < 1e-6 else 'FAIL'))
    return err < 1e-6


if __name__ == '__main__':
    res = [test1_recur1_identity(), test2_manual_expansion(),
           test3_router_called_each_iteration(), test4_gradients_through_all(),
           test5_eval_batch_independence()]
    print('ALL PASS' if all(res) else 'SOME FAILED')
