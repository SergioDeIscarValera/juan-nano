# Run a queue of trainings and judge each one on validation and never-seen tasks, never on the exam.
# -Cores: bit mask of the fast cores (0xFFFF on an i7-14700HX, 0xFFF on a Core 7 240H); Windows may leave a background training on a slow one.
param([long]$Cores = 0)
if ($Cores) { (Get-Process -Id $PID).ProcessorAffinity = [IntPtr]$Cores }
Set-Location $PSScriptRoot; New-Item -ItemType Directory -Force out\ab | Out-Null
$env:HF_HOME = "$PSScriptRoot\.cache\hf"; $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"; $env:PYTHONUTF8 = "1"; $env:PYTHONPATH = "scripts"; $env:PYTHONUNBUFFERED = "1"; $env:USE_HUB_KERNELS = "NO"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
# queue.txt: one job per line, "name | arguments of train.py". Finished jobs are skipped.
$runs = [ordered]@{}
Get-Content queue.txt | ? { $_ -match '\|' } | % { $n, $v = $_ -split '\|', 2; $runs[$n.Trim()] = $v.Trim() }
function Log($s) { "$s $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 out\ab.log }
$models = @()
foreach ($n in $runs.Keys) {
    if (-not (Test-Path out\ab\$n\model.safetensors)) {
        Log "== $n"
        cmd /c ".venv\Scripts\python.exe scripts/train.py --out out/ab/$n --epochs 1 --batch-tokens 4096 $($runs[$n]) >> out\ab.log 2>&1"
        Log "== $n exit $LASTEXITCODE"
        if ($LASTEXITCODE -ne 0) { continue }
    }
    $models += "$n=out/ab/$n"
    cmd /c ".venv\Scripts\python.exe scripts/compare.py v1=out/juan-nano v2=out/juan-nano-v2 $($models -join ' ') juanito=teacher --ref v1 --sets val=data-v2/val.strict.jsonl unseen=data-v2/ood.strict.jsonl --out out/ab.json > out\ab-compare.log 2>&1"
    Log "== judged $n exit $LASTEXITCODE"
}
Log "QUEUE DONE"
