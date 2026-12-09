$url = "https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl"
$out = "C:\Users\34318\Desktop\embedding is all you need\10.16\spec\小模型对照\data\pretrain_t2t_mini.jsonl"
for ($i = 0; $i -lt 200; $i++) {
  & curl.exe -L --retry 20 --retry-delay 5 --retry-all-errors --connect-timeout 30 -C - -o "$out" $url 2>&1 | Out-Null
  if ((Test-Path $out) -and ((Get-Item $out).Length -ge 1241000000)) { break }
  Start-Sleep -Seconds 5
}
