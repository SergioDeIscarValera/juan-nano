# Same 24,000 rows, one epoch, one change at a time. Judged on validation and never-seen tasks, not on the exam.
Set-Location $PSScriptRoot; New-Item -ItemType Directory -Force out\ab | Out-Null
$env:HF_HOME = "$PSScriptRoot\.cache\hf"; $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"; $env:PYTHONUTF8 = "1"; $env:PYTHONPATH = "scripts"; $env:PYTHONUNBUFFERED = "1"; $env:USE_HUB_KERNELS = "NO"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$runs = [ordered]@{
    "lora-trust"   = "--lora 32 --lr 2e-4 --trust-teacher"
    "lora-filter"  = "--lora 32 --lr 2e-4"
    "full-trust"   = "--lr 3e-5 --trust-teacher"
    "full-soft"    = "--lr 1e-5 --trust-teacher"
    "lora-imitate" = "--lora 32 --lr 2e-4 --trust-teacher --kd 0.9"
}
function Log($s) { "$s $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 out\ab.log }
$models = @()
foreach ($n in $runs.Keys) {
    if (-not (Test-Path out\ab\$n\model.safetensors)) {
        Log "== $n"
        cmd /c ".venv\Scripts\python.exe scripts/train.py --data data-ab --out out/ab/$n --epochs 1 --batch-tokens 4096 $($runs[$n]) >> out\ab.log 2>&1"
        Log "== $n exit $LASTEXITCODE"
        if ($LASTEXITCODE -ne 0) { continue }
    }
    $models += "$n=out/ab/$n"
    cmd /c ".venv\Scripts\python.exe scripts/compare.py v1=out/juan-nano v2=out/juan-nano-v2 $($models -join ' ') juanito=teacher --ref v1 --sets val=data-v2/val.strict.jsonl unseen=data-v2/ood.strict.jsonl --out out/ab.json > out\ab-compare.log 2>&1"
    Log "== judged $n exit $LASTEXITCODE"
}
Log "ABLATION DONE"
