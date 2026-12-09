#!/usr/bin/env bash
# 重训全链：r=1（两轮）→ r=4（两轮），每阶段结束把检查点导出成**版本化副本**。
#
# 为什么要导出：official_train.py 每个评估点都会无条件覆盖 --ckpt 指向的文件，
# 且没有 best-only 文件。上一次就是因此在整个实例上只留了一份"最新状态"，实例一删全丢。
#
# 用法（在服务器的 /root/exp 下）：
#   bash code/retrain_all.sh            # 跑全部四个阶段
#   bash code/retrain_all.sh r4s2       # 只跑某一阶段
#
# 阶段名：r1s1 r1s2 r4s1 r4s2
#
# 跑之前先确认：
#   data/docs_mini.npy       第 1 轮数据（r=1/r=4 第一阶段共用）
#   data/docs_full2.npy      第 2 轮数据（含 2,538,475 篇，2 epochs ≈ 19.8k 步）
#   data/docs_full2_val.npy  第 2 轮验证集（前 960 篇用于训练期评估）

set -u
cd "$(dirname "$0")/.." || exit 1
EXP="$(pwd)"
PY=${PY:-python3}
CODE="$EXP/code"
DATA="$EXP/data"
CKPT="$EXP/ckpt"
RES="$EXP/results"
LOG="$EXP/logs"
EXPORT="$CKPT/export"
mkdir -p "$CKPT" "$RES" "$LOG" "$EXPORT"

COMMON="--mlp-bias --batch 16 --accum 16 --epochs 2 --lr 5e-4 --clip 1.0 \
--seed 42 --compile --eval-batches 120 --train-probe 32"

# 阶段名 | r | 训练数据 | 验证数据 | 起始检查点(空=从头) | lr-offset | 输出前缀
run_stage () {
  local name="$1" R="$2" TRAIN="$3" VAL="$4" INIT="$5" OFFSET="$6" OUT="$7"
  local CK="$CKPT/${name}.pt"
  echo "=============================================================="
  echo " 阶段 $name : r=$R  data=$(basename "$TRAIN")  lr-offset=$OFFSET"
  echo " ckpt=$CK   out=$OUT"
  echo "=============================================================="

  # 续训：若本阶段检查点已存在就 resume；否则把上一阶段终态拷成本阶段起点
  local RESUME=""
  if [ -f "$CK" ]; then
    RESUME="--resume"
    echo "   [resume] 发现已有 $CK，从断点继续"
  elif [ -n "$INIT" ] && [ -f "$INIT" ]; then
    cp -f "$INIT" "$CK"
    RESUME="--resume"
    echo "   [warm start] 以 $INIT 为起点 -> $CK"
  else
    echo "   [from scratch] 随机初始化"
  fi

  local t0=$(date +%s)
  while true; do
    $PY "$CODE/official_train.py" \
      --r "$R" $COMMON \
      --train-file "$TRAIN" --val-file "$VAL" \
      --ckpt "$CK" --out "$OUT" --lr-offset "$OFFSET" \
      ${RESUME:---resume} 2>&1 | tee -a "$LOG/${name}.log"
    local rc=${PIPESTATUS[0]}
    local last=$(grep -c "^  ep" "$LOG/${name}.log" 2>/dev/null || echo 0)
    echo "   [exit $rc] 已记录 $last 个评估点"

    # 训练脚本正常跑完会打印"最终 val"；没打印说明中断，接着 resume
    if grep -q "最终 val" <(tail -40 "$LOG/${name}.log"); then
      echo "   >>> $name 完成"
      break
    fi
    if [ "$rc" -eq 0 ] && [ "$last" -gt 0 ]; then
      echo "   >>> $name 进程正常退出且已有评估点，视为完成"
      break
    fi
    echo "   >>> 异常中断，10 秒后 resume"
    sleep 10
  done

  # ★ 关键：导出**版本化副本**，避免被下一阶段或下一轮覆盖
  local step=$(python3 - "$CK" <<'EOF' 2>/dev/null || echo "unknown"
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(ck.get("opt_step", "unknown"))
EOF
)
  local stamp=$(date +%m%d_%H%M)
  cp -f "$CK" "$EXPORT/${name}__step${step}__${stamp}.pt"
  ls -lh "$EXPORT/${name}__step${step}__${stamp}.pt" | awk '{print "   [export] " $9 "  " $5}'
  echo "   >>> 立刻取回本地：bash code/pull_ckpt.sh   （或在本机跑 pull_ckpt.ps1）"
  echo "   累计耗时 $(( ($(date +%s)-t0)/60 )) 分钟"
}

WANT="${1:-all}"
case "$WANT" in
  all|r1s1) run_stage r1s1 1 "$DATA/docs_mini.npy"   "$DATA/docs_mini_val.npy"   "" \
             0 "$RES/r1_s1.jsonl" ;;
esac
case "$WANT" in
  all|r1s2) run_stage r1s2 1 "$DATA/docs_full2.npy"  "$DATA/docs_full2_val.npy" "$CKPT/r1s1.pt" \
             10134 "$RES/r1_s2.jsonl" ;;
esac
case "$WANT" in
  all|r4s1) run_stage r4s1 4 "$DATA/docs_mini.npy"   "$DATA/docs_mini_val.npy"   "" \
             0 "$RES/r4_s1.jsonl" ;;
esac
case "$WANT" in
  all|r4s2) run_stage r4s2 4 "$DATA/docs_full2.npy"  "$DATA/docs_full2_val.npy" "$CKPT/r4s1.pt" \
             9884 "$RES/r4_s2.jsonl" ;;
esac

echo
echo "全部完成。检查点导出在 $EXPORT"
ls -lh "$EXPORT" 2>/dev/null | tail -n +2 | awk '{print "  " $9 "  " $5}'
echo
echo "⚠️ 不要只依赖服务器磁盘：在本机执行 pull_ckpt.ps1 把 export/ 与 results/ 拉回来。"
