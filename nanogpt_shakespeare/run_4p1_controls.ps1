$ErrorActionPreference = "Continue"
$py = "C:\Users\34318\AppData\Local\Temp\py310cu\python.exe"
Set-Location "C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare"
$log = "runs\_driver_4p1_controls.log"
function Say($m) { $line = "[$(Get-Date -Format 'HH:mm:ss')] $m"; Write-Output $line; Add-Content -Path $log -Value $line }
Say "1500-step controls start"

$runs = @(
  @{cfg="configs/ctrl_dist.py"; out="runs/ctrl_dist_r1500"; seed=1337},
  @{cfg="configs/ctrl_rand.py"; out="runs/ctrl_rand_r1500"; seed=1337}
)

foreach ($r in $runs) {
  Say "BEGIN $($r.out) seed=$($r.seed) cfg=$($r.cfg)"
  & $py train.py --config $r.cfg --out-dir $r.out --seed $r.seed --stop-at 1500 *>> "runs\_driver_4p1_controls.log"
  Say "END   $($r.out) exit=$LASTEXITCODE"
}
Say "1500-step controls done"
