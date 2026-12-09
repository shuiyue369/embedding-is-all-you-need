$ErrorActionPreference = "Continue"
$py = "C:\Users\34318\AppData\Local\Temp\py310cu\python.exe"
Set-Location "C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare"
$log = "runs\_driver_4p1_1500.log"
function Say($m) { $line = "[$(Get-Date -Format 'HH:mm:ss')] $m"; Write-Output $line; Add-Content -Path $log -Value $line }
Say "1500-step early readout start"

$runs = @(
  @{cfg="configs/diag.py";      out="runs/diag_r1500";      seed=1337},
  @{cfg="configs/so_temp.py";   out="runs/so_temp_r1500";   seed=1337},
  @{cfg="configs/ctrl_temp.py"; out="runs/ctrl_temp_r1500"; seed=1337},
  @{cfg="configs/so_full.py";   out="runs/so_full_r1500";   seed=1337}
)

foreach ($r in $runs) {
  Say "BEGIN $($r.out) seed=$($r.seed) cfg=$($r.cfg)"
  & $py train.py --config $r.cfg --out-dir $r.out --seed $r.seed --stop-at 1500 *>> "runs\_driver_4p1_1500.log"
  Say "END   $($r.out) exit=$LASTEXITCODE"
}
Say "1500-step early readout done"
