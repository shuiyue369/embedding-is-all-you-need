#!/bin/bash
source /root/ai-env.sh
cd /root/mm26
python -u - <<'PYEOF' >> runs/vocabmat.log 2>&1
import sys, os, math, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/root/mm26/code")
from mm26_vocabmat import SmallLMVocabMat

PAD, IGN = 0, -100
STEPS, DOCS, TOK = 9908, 256, 256*340
dev = "cuda"
torch.manual_seed(101)
torch.backends.cuda.matmul.allow_tf32 = True
os.makedirs("/root/mm26/runs", exist_ok=True)

def perm_for(seed, epoch, n):
    ss = np.random.SeedSequence([int(seed), 1, int(epoch)])
    return np.random.default_rng(ss).permutation(n)

def lr_at(s):
    return 5e-4*(0.1+0.45*(1+math.cos(math.pi*min(1.0, s/STEPS))))

m = SmallLMVocabMat(vocab=6400, d=512, r=4, n_blocks=8, n_heads=8, n_kv=2,
                    hd=64, inter=1408, readout="res", mlp_bias=True).to(dev)
print(f"  [vocabmat_r4_s101] 参数 {m.n_params():,}  micro 8 accum 32  tokens/step {TOK:,}", flush=True)
tr = np.load("/root/mm26/data/docs_mini.npy", mmap_mode="r")
va = np.load("/root/mm26/data/docs_mini_val.npy")
print(f"  [vocabmat_r4_s101] 训练 {len(tr):,} 验证 {len(va)}", flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=5e-4, fused=True)

@torch.no_grad()
def evaluate():
    m.eval(); ce=a1=a5=nb=0
    for s in range(0, len(va), 8):
        ids = torch.as_tensor(np.asarray(va[s:s+8]), dtype=torch.long).to(dev)
        lab = ids.clone(); lab[ids==PAD]=IGN
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
        o = o.float(); y = lab[:,1:]
        ce += F.cross_entropy(o.reshape(-1,o.size(-1)), y.reshape(-1), ignore_index=IGN, reduction="sum").item()
        valid = y!=IGN; nb += valid.sum().item()
        pred = o.argmax(-1); a1 += ((pred==y)&valid).sum().item()
        t5 = o.topk(5,-1).indices; a5 += ((t5==y.unsqueeze(-1)).any(-1)&valid).sum().item()
    m.train(); return ce/nb, a1/nb, a5/nb, nb

next_eval, seen, t0 = 1e8, 0, time.time()
for step in range(STEPS):
    ep = step // 4954
    if step % 4954 == 0:
        order = perm_for(101, ep, len(tr))
    lo = (step % 4954)*DOCS
    docs = order[lo:lo+DOCS]
    lr = lr_at(step)
    for g in opt.param_groups: g["lr"]=lr
    opt.zero_grad(set_to_none=True); tot=0.0
    for k in range(32):
        idx = docs[k*8:(k+1)*8]
        ids = torch.as_tensor(np.asarray(tr[idx]), dtype=torch.long).to(dev)
        lab = ids.clone(); lab[ids==PAD]=IGN
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
            loss = F.cross_entropy(o.reshape(-1,o.size(-1)).float(), lab[:,1:].reshape(-1), ignore_index=IGN)
        (loss/32).backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); seen += TOK
    if step % 20 == 0:
        print(f"  [vocabmat_r4_s101] step {step:>5} loss {tot/32:.4f} lr {lr:.3e} "
              f"{(time.time()-t0)/(step+1):.2f}s/step mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB "
              f"tokens {seen:,}", flush=True)
    if seen >= next_eval or step == STEPS-1:
        vl,t1,t5,nb = evaluate()
        print(f"  [vocabmat_r4_s101] step {step+1} VAL {vl:.4f} ppl {math.exp(vl):.2f} "
              f"top1 {t1*100:.2f}% top5 {t5*100:.2f}%", flush=True)
        next_eval += 1e8
    if step % 100 == 0 or step == STEPS-1:
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step+1},
                   "/root/mm26/runs/vocabmat_s101_latest.pt")
vl,t1,t5,nb = evaluate()
print(f"  [vocabmat_r4_s101] === 最终 val {vl:.4f} ppl {math.exp(vl):.2f} "
      f"top1 {t1*100:.2f}% top5 {t5*100:.2f}% token {nb} 用时 {(time.time()-t0)/60:.1f} 分钟 ===", flush=True)
torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": STEPS},
           "/root/mm26/runs/vocabmat_s101_final.pt")
PYEOF
echo "VOCABMAT DONE rc=$? $(date)" >> runs/vocabmat.pair.log
