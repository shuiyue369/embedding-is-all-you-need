# 把服务器上的检查点、结果、日志**全部拉回本地**（在 Windows 本机运行）。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File .\pull_ckpt.ps1
#   powershell -ExecutionPolicy Bypass -File .\pull_ckpt.ps1 -Loop 600     # 每 10 分钟拉一次
#
# 为什么要这个：official_train.py 在每个评估点都覆盖同一个 --ckpt 文件，没有版本化快照。
# 2026-10-27 已因服务器实例被释放而永久丢失过一次权重。

param(
  [string]$Key    = (Join-Path $env:USERPROFILE ".ssh\rd.pem"),
  [string]$Server = "root@14.103.81.51",
  [string]$Remote = "/root/exp",
  [string]$Local  = $PSScriptRoot,
  [int]$Every     = 0
)

$scpOpts = @("-i", $Key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
             "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15")

function PullOnce {
  Write-Host ("== {0} 开始拉取 ==" -f (Get-Date -Format "HH:mm:ss"))

  $dstCk = Join-Path $Local "ckpt\from_server"
  New-Item -ItemType Directory -Path $dstCk -Force | Out-Null

  # 1) 版本化导出（最重要，不受下一轮覆盖影响）
  scp @scpOpts ("{0}:{1}/ckpt/export/*.pt" -f $Server, $Remote) "$dstCk" 2>&1 | ForEach-Object { Write-Host "  ckpt  $_" }

  # 2) 当前活动检查点（可能比 export 更新）
  scp @scpOpts ("{0}:{1}/ckpt/*.pt" -f $Server, $Remote) "$dstCk" 2>&1 | ForEach-Object { Write-Host "  ckpt  $_" }

  # 3) 结果 + 日志
  foreach ($sub in @("results", "logs")) {
    $d = Join-Path $Local $sub
    New-Item -ItemType Directory -Path $d -Force | Out-Null
    scp @scpOpts ("{0}:{1}/{2}/*" -f $Server, $Remote, $sub) "$d" 2>&1 | ForEach-Object { Write-Host ("  {0}  {1}" -f $sub, $_) }
  }

  $pt = Get-ChildItem $dstCk -Filter *.pt -ErrorAction SilentlyContinue
  if ($pt) {
    $sum = ($pt | Measure-Object -Property Length -Sum).Sum
    Write-Host ("  本地 ckpt\from_server ：{0} 个文件 / {1:N1} GB" -f $pt.Count, ($sum / 1GB))
  } else {
    Write-Host "  本地 ckpt\from_server ：空（连不上，或服务器上没有 .pt）"
  }
  Write-Host "== 完成 =="
}

PullOnce
if ($Every -gt 0) {
  Write-Host ("进入循环模式：每 {0} 秒拉一次（Ctrl+C 退出）" -f $Every)
  while ($true) {
    Start-Sleep -Seconds $Every
    PullOnce
  }
}
