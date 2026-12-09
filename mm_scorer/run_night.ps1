# Resume the paused all-arm run from its step-1750 checkpoint.
$py = 'C:/Users/34318/Desktop/V4flash工作区/M3FD-pipeline/.venv-tardal/Scripts/python.exe'
$dir = 'C:/Users/34318/Desktop/embedding is all you need/mm_scorer'
Set-Location $dir
New-Item -ItemType Directory -Force -Path logs | Out-Null
& $py -u mm_train.py --mode all --seed 1337 --micro 4 --accum 8 --ctx 128 `
    --steps 3000 --resume "$dir/runs/mm_all_s1337_best.pt" *> logs/night_all_s1337.log
