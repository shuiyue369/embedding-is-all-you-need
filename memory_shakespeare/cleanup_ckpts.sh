#!/bin/bash
# remove only .pt checkpoints whose run curves are already in metrics/logs
cd /root/convmem
echo '=== to delete ==='
LIST="
runs/eval_test/last.pt runs/eval_test/best.pt
runs/resume_test/last.pt
runs/smoke_ddp4/last.pt
runs/tp8/last.pt
runs/rt2/last.pt runs/rt3/last.pt
runs_cmp/cmp_s39_200m/last.pt runs_cmp/cmp_s39_200m/best.pt
runs_cmp/cmp_s24_200m/last.pt runs_cmp/cmp_s24_200m/best.pt
runs50b/lowlr/last.pt runs50b/lowlr/final.pt
runs50b/anneal0/last.pt runs50b/anneal0/final.pt
runs/convmem_4ch_124m_10b/ckpt_200M.pt runs/convmem_4ch_124m_10b/ckpt_500M.pt
runs/convmem_4ch_124m_10b/best.pt
runs/convmem_124m_10b_a2/best.pt
"
total=0
for f in $LIST; do
  if [ -f "$f" ]; then
    sz=$(stat -c%s "$f")
    total=$((total+sz))
    printf '%8.1f MB  %s\n' $(echo "scale=1; $sz/1048576" | bc) "$f"
    rm -f "$f"
  fi
done
printf 'freed %.1f GB\n' $(echo "scale=2; $total/1073741824" | bc)
echo '=== kept ==='
find . -name '*.pt' -printf '%8.1f MB  %p\n' -size +10M | sort -n
df -h / | tail -1
