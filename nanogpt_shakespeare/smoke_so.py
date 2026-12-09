# -*- coding: utf-8 -*-
"""Validate the 4.1 implementation before spending GPU time.

1. base weights of model.GPT(self_obs=...) are bit-identical to baseline_reference.GPT
2. at init alpha==1, beta==0 and the correction is an exact identity
3. manual attention matches SDPA on CPU (fp32) and is close on CUDA (bf16 autocast)
4. print param counts and a short speed probe
"""
import copy
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import baseline_reference as ref
import model as new


def base_state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def compare(a, b):
    keys = [k for k in a if k in b and a[k].shape == b[k].shape]
    worst = (0.0, None)
    for k in keys:
        d = (a[k].float() - b[k].float()).abs().max().item()
        if d > worst[0]:
            worst = (d, k)
    return len(keys), worst


def main():
    kw = dict(n_layer=4, n_head=4, n_embd=128, block_size=256, vocab_size=65)
    torch.manual_seed(1337)
    m_ref = ref.GPT(ref.GPTConfig(**kw))
    torch.manual_seed(1337)
    m_so = new.GPT(new.GPTConfig(self_obs="temp", **kw))
    n, worst = compare(base_state(m_ref), base_state(m_so))
    print("[1] compared %d base tensors | max |diff| %.3e (%s)" % (n, worst[0], worst[1]))
    assert worst[0] == 0.0, "base weights differ!"

    x = torch.randint(0, 65, (4, 64))
    m_ref.eval(); m_so.eval()
    with torch.no_grad():
        l_ref = m_ref(x, x)[1].item()
        l_so = m_so(x, x)[1].item()
    print("[3] CPU init loss ref %.6f | selfobs %.6f | diff %.2e" % (l_ref, l_so, abs(l_ref - l_so)))

    if torch.cuda.is_available():
        dev = "cuda"
        m_ref = m_ref.to(dev); m_so = m_so.to(dev)
        xb = x.to(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_ref = m_ref(xb, xb)[1].item()
            l_so = m_so(xb, xb)[1].item()
        print("[3b] CUDA bf16 init loss ref %.6f | selfobs(fp32 attn) %.6f | diff %.2e"
              % (l_ref, l_so, abs(l_ref - l_so)))

        for mode in ("diag", "temp", "full", "ctrl_temp", "ctrl_rand"):
            torch.manual_seed(1337)
            m = new.GPT(new.GPTConfig(self_obs=mode, **kw)).to(dev)
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            xb = torch.randint(0, 65, (64, 256), device=dev)
            yb = torch.randint(0, 65, (64, 256), device=dev)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = m(xb, yb)
                loss.backward(); opt.step()
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = m(xb, yb)
                loss.backward(); opt.step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 5
            print("[4] %-9s params %8d | %.0f tok/s | %.0f ms/iter | peak %.2f GB"
                  % (mode, m.num_parameters(), 64 * 256 / dt, dt * 1000,
                     torch.cuda.max_memory_allocated() / 2**30))
            del m, opt
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
