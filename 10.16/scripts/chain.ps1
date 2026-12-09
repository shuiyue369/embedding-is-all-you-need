$ErrorActionPreference = "Continue"
$py = "C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$root = "C:\Users\34318\Desktop\embedding is all you need\10.16"
$logs = "$root\logs"
Set-Location "C:\Users\34318\Desktop\embedding is all you need"

# --- 1) 等 senti 扫描结束（检查 r=16 的检查点是否出现）---
for ($i = 0; $i -lt 360; $i++) {
    if (Test-Path "$logs\ckpt_cls_senti_r16_d256_b2_s0.pt") { break }
    Start-Sleep -Seconds 20
}
Write-Host "=== senti sweep appears finished, starting LM sweep ==="

# --- 2) 语言模型 r 扫描（修好初始化后重跑；20M token，token:参数 = 10.9:1）---
& $py -u "$root\scripts\train_lm.py" --r-list 1,2,4,8,12,16 --d 256 --blocks 2 `
    --tokens 20000000 --batch 32 --block 128 --vocab 1000 --lr 0.0015 `
    --log-every 2000 --out-dir $logs *> "$logs\_sweep_lm20M.txt"
Write-Host "=== LM sweep done ==="

# --- 3) LCQMC 句对匹配 r 扫描 ---
& $py -u "$root\scripts\train_cls.py" --task lcqmc --r-list 1,2,4,8,12,16 --d 256 `
    --blocks 2 --steps 800 --batch 32 --block 128 --vocab 3000 --lr 0.0015 `
    --eval-every 100 --readout-scale inv_r --out-dir $logs *> "$logs\_cls_lcqmc.txt"
Write-Host "=== lcqmc sweep done ==="

# --- 4) 探针：冻结模型 + 线性探针（保留 / 提取 / 维数匹配）---
$cks = Get-ChildItem "$logs\ckpt_cls_senti_*.pt" | ForEach-Object { $_.FullName }
& $py -u "$root\scripts\probe.py" --task senti --n-fit 6000 --n-eval 1500 --ckpt @cks *> "$logs\_probe_senti.txt"
$cks2 = Get-ChildItem "$logs\ckpt_cls_lcqmc_*.pt" | ForEach-Object { $_.FullName }
& $py -u "$root\scripts\probe.py" --task lcqmc --n-fit 6000 --n-eval 1500 --ckpt @cks2 *> "$logs\_probe_lcqmc.txt"
Write-Host "=== probes done ==="

# --- 5) 行利用诊断 ---
& $py -u "$root\scripts\diag_rows.py" --task senti --ckpt @cks *> "$logs\_diag_rows_senti.txt"
& $py -u "$root\scripts\diag_rows.py" --task lcqmc --ckpt @cks2 *> "$logs\_diag_rows_lcqmc.txt"

# --- 6) 汇总 + 画图 ---
& $py -u "$root\scripts\summarize.py" *> "$logs\_summary.txt"
& $py -u "$root\scripts\make_plots.py" *>> "$logs\_summary.txt"
Write-Host "=== ALL DONE ==="
