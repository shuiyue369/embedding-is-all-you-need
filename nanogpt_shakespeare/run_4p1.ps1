$ErrorActionPreference = "Continue"
$py = "C:\Users\34318\AppData\Local\Temp\py310cu\python.exe"
Set-Location "C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare"
$log = "runs\_driver_4p1.log"
function Say($m) { $line = "[$(Get-Date -Format 'HH:mm:ss')] $m"; Write-Output $line; Add-Content -Path $log -Value $line }
Say "driver restart 2 (distance fixed)"

$runs = @(
  @{cfg="configs/diag.py";      out="runs/diag_s1337";      seed=1337},
  @{cfg="configs/so_temp.py";   out="runs/so_temp_s1337";   seed=1337},
  @{cfg="configs/ctrl_temp.py"; out="runs/ctrl_temp_s1337"; seed=1337},
  @{cfg="configs/so_temp.py";   out="runs/so_temp_s1338";   seed=1338},
  @{cfg="configs/ctrl_temp.py"; out="runs/ctrl_temp_s1338"; seed=1338},
  @{cfg="configs/so_full.py";   out="runs/so_full_s1337";   seed=1337},
  @{cfg="configs/so_full.py";   out="runs/so_full_s1338";   seed=1338},
  @{cfg="configs/ctrl_dist.py"; out="runs/ctrl_dist_s1337"; seed=1337},
  @{cfg="configs/ctrl_rand.py"; out="runs/ctrl_rand_s1337"; seed=1337}
)

foreach ($r in $runs) {
  Say "BEGIN $($r.out) seed=$($r.seed) cfg=$($r.cfg)"
  & $py train.py --config $r.cfg --out-dir $r.out --seed $r.seed *>> "runs\_driver_4p1.log"
  Say "END   $($r.out) exit=$LASTEXITCODE"
}
Say "driver done"
