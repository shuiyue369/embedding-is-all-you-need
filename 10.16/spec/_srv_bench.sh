#!/bin/bash
cd /root/exp
echo "=== 代码冒烟（2 block, 小 token）==="
python3 train/train_spec.py --corpus thuc --r 4 --blocks 2 --tokens 400000 \
  --vocab 4000 --batch 16 --eval-every 50 --patience 3 --eval-nb 8 \
  --out /root/exp/results/_smoke.jsonl 2>&1 | tail -6
echo
echo "=== 速度基准（5 block）==="
python3 - <<'PY'
import sys, time, torch
sys.path.insert(0, '/root/exp/models'); sys.path.insert(0, '/root/exp/train')
from rowmodel_spec import SpecTransformer
DEV='cuda'; V=4002; d=256; L=128
for r in (1,2,4):
    for bs in (32,64,128):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m=SpecTransformer(V,d=d,r=r,n_blocks=5,mlp='3d',causal=True).to(DEV)
            ids=torch.randint(0,V,(bs,L),device=DEV); y=torch.randint(0,V,(bs,L),device=DEV)
            opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
            for i in range(4):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    o=m(ids); loss=torch.nn.functional.cross_entropy(o.reshape(-1,V),y.reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                if i==1:
                    torch.cuda.synchronize(); t0=time.time()
            torch.cuda.synchronize()
            ms=(time.time()-t0)/2*1000
            peak=torch.cuda.max_memory_allocated()/1e9
            tok=bs*L
            print(f'  r={r} bs={bs:>3}: {ms:7.0f} ms/step  {tok/ms*1000/1000:6.1f} ktok/s  peak {peak:5.2f} GB')
            del m,opt,ids,y,o,loss; torch.cuda.empty_cache()
        except Exception as e:
            print(f'  r={r} bs={bs:>3}: FAIL {type(e).__name__} {str(e)[:60]}')
            torch.cuda.empty_cache()
PY
