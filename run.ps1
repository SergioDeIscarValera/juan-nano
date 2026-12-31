# Windows runner for an 8 GB NVIDIA card. Steps: baseline | translate | assemble | label | extend | train | eval
param([string[]]$Steps = @("baseline", "label", "train", "eval"), [string[]]$TrainArgs = @("--lora", "32", "--lr", "2e-4", "--batch-tokens", "4096"), [string]$Out = "out/juan-nano", [string]$Data = "data")
Set-Location $PSScriptRoot; New-Item -ItemType Directory -Force out | Out-Null
$env:HF_HOME = "$PSScriptRoot\.cache\hf"; $env:HF_HUB_DISABLE_TELEMETRY = "1"; $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"; $env:PYTHONUTF8 = "1"; $env:PYTHONPATH = "scripts"; $env:PYTHONUNBUFFERED = "1"; $env:USE_HUB_KERNELS = "NO"
$Steps = $Steps -split ","; $TrainArgs = $TrainArgs -split ","
# keep Windows out of modern standby while this script is alive
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$V2 = Test-Path "$Data\spec.jsonl"
function Step($name, $argv) {
    "== $name $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 out\run.log
    & cmd /c ".venv\Scripts\python.exe $($argv -join ' ') >> out\run.log 2>&1"
    "== $name exit $LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 out\run.log
    if ($LASTEXITCODE -ne 0) { "RUN FAILED at $name" | Out-File -Append -Encoding utf8 out\run.log; exit 1 }
}
if ($Steps -contains "baseline") { Step baseline @("scripts/evaluate.py", "Qwen/Qwen3-0.6B", "--out", "out/base-811.json", "--max-tokens", "4096") }
if ($Steps -contains "translate") { Step translate @("scripts/translate.py", "--dir", $Data) }
if ($Steps -contains "assemble") { Step assemble @("scripts/assemble.py", "--dir", $Data) }
if ($Steps -contains "label") { Step label (@("scripts/label.py", "$Data/val.jsonl") + @(if ($V2 -and (Get-Item "$Data\ood.jsonl").Length) { "$Data/ood.jsonl" }) + @("$Data/train.jsonl", "--bits", "8", "--max-tokens", "4096")) }
if ($Steps -contains "extend") { Step extend @("scripts/extend.py", "--add", $Data) }
if ($Steps -contains "train") { Step train (@("scripts/train.py", "--data", $Data, "--out", $Out) + $TrainArgs) }
if ($Steps -contains "eval") { Step eval @("scripts/evaluate.py", $Out, "--out", "$Out-811.json", "--max-tokens", "4096") }
if ($V2 -and $Steps -contains "eval") { Step ood @("scripts/evaluate.py", $Out, "--data", "$Data/ood.jsonl", "--out", "$Out-ood.json", "--max-tokens", "4096") }
"RUN DONE" | Out-File -Append -Encoding utf8 out\run.log
