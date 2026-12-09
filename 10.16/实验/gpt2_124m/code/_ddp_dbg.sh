cd /root/exp/code
rm -f /tmp/ddp2.jsonl /tmp/w2.pt
CUDA_VISIBLE_DEVICES=0,1 timeout 600 python3 -m torch.distributed.run --standalone \
  --nproc_per_node=2 -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp \
  --steps 1 --eval-every 1000 --save-every 1 --seed 1337 \
  --data-dir /root/data/fineweb10B --out /tmp/ddp2.jsonl --ckpt /tmp/w2.pt 2>&1 | grep -vE "^\s*$" | head -40