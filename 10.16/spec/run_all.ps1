# 无人值守顺序训练执行器
# 顺序跑 c2 -> c3 -> c1，每个配置训到过拟合（patience=3）或跑满 3B token。
# OOM 时自动把 batch 减半、accum 翻倍（保持等效批次 128），带 --resume 重试。
$ErrorActionPreference = "Continue"
$root = "C:\Users\34318\Desktop\embedding is all you need"
$py = "$root\..\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
$train = Join-Path $root "10.16\spec\train\train_spec.py"
$res = Join-Path $root "10.16\spec\results"
$logs = Join-Path $root "10.16\spec\logs"
$status = Join-Path $logs "run_all_status.txt"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Note($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg
    Add-Content -Path $status -Value $line -Encoding UTF8
}

$cfgs = @(
    [pscustomobject]@{ Name = "c2_r1_d512_b2"; R = 1; D = 512; B = 2 },
    [pscustomobject]@{ Name = "c3_r2_d512_b2"; R = 2; D = 512; B = 2 },
    [pscustomobject]@{ Name = "c1_r4_d256_b5"; R = 4; D = 256; B = 5 }
)

Note "===== 执行器启动，共 $($cfgs.Count) 个配置 ====="

foreach ($c in $cfgs) {
    $out = Join-Path $res ("long_" + $c.Name + ".jsonl")
    $log = Join-Path $logs ($c.Name + ".log")
    $ckpt = Join-Path $res ("ckpt_" + $c.Name + ".pt")
    $done = Join-Path $res ("DONE_" + $c.Name + ".txt")
    if (Test-Path $done) { Note "$($c.Name) 已完成，跳过"; continue }

    $batch = 16
    $accum = 8
    $attempt = 0
    $ok = $false
    while ($attempt -lt 3 -and -not $ok) {
        $attempt++
        Note "启动 $($c.Name) 第 $attempt 次 (batch=$batch accum=$accum)"
        $a = @(
            "`"$train`"", "--corpus", "thuc", "--r", $c.R, "--d", $c.D,
            "--blocks", $c.B, "--batch", $batch, "--accum", $accum,
            "--tokens", "3000000000", "--eval-every", "2000", "--eval-nb", "32",
            "--patience", "3", "--out", "`"$out`"", "--ckpt", "`"$ckpt`"", "--resume"
        )
        $argline = $a -join " "
        $proc = Start-Process -FilePath $py -ArgumentList $argline `
            -RedirectStandardOutput $log -RedirectStandardError ($log + ".err") `
            -NoNewWindow -PassThru -Wait
        $code = $proc.ExitCode

        $tail = ""
        if (Test-Path $log) { $tail = (Get-Content $log -Tail 40 -ErrorAction SilentlyContinue) -join "`n" }
        $errTail = ""
        if (Test-Path ($log + ".err")) { $errTail = (Get-Content ($log + ".err") -Tail 40 -ErrorAction SilentlyContinue) -join "`n" }

        if ($tail -match "最佳 val_loss") {
            Note "$($c.Name) 正常结束（早停或跑满预算）"
            Set-Content -Path $done -Value "ok" -Encoding UTF8
            $ok = $true
        }
        elseif (($tail + $errTail) -match "OutOfMemory|CUDA out of memory") {
            Note "$($c.Name) 遇到 OOM，降批重试"
            $batch = [Math]::Max(4, [int]($batch / 2))
            $accum = $accum * 2
        }
        else {
            Note "$($c.Name) 异常退出 code=$code，30 秒后重试"
            Start-Sleep -Seconds 30
        }
    }
    if (-not $ok) { Note "$($c.Name) 三次尝试均失败，跳过" }
}

Note "===== 全部配置处理完毕 ====="
