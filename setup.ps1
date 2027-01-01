# Prepare a Windows PC with an NVIDIA card: everything stays inside this folder. Run again to resume.
# -Generate also fetches llama.cpp and the 4B model that writes questions. -Teacher fetches the 4B teacher (8 GB).
param([switch]$Generate, [switch]$Teacher)
Set-Location $PSScriptRoot; $ErrorActionPreference = "Continue"; $ProgressPreference = "SilentlyContinue"; New-Item -ItemType Directory -Force out, .cache\bin, .cache\llama\bin | Out-Null
$env:UV_HTTP_TIMEOUT = "900"; $env:UV_CACHE_DIR = "$PWD\.cache\uv"; $env:UV_PYTHON_INSTALL_DIR = "$PWD\.cache\python"; $env:HF_HOME = "$PWD\.cache\hf"; $env:HF_HUB_DISABLE_TELEMETRY = "1"; $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"; $env:PYTHONUTF8 = "1"
function Say($s) { "$(Get-Date -Format T) $s" | Out-File -Append -Encoding utf8 out\setup.log }
function Need($name, $ok) { if ($ok) { Say "$name ok" } else { Say "SETUP FAILED at $name"; exit 1 } }
$uv = ".cache\bin\uv.exe"; $py = ".venv\Scripts\python.exe"
$gpu = nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; Need "card: $gpu" ($LASTEXITCODE -eq 0)
if (-not (Test-Path $uv)) { curl.exe -sfL -o .cache\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip; Expand-Archive -Force .cache\uv.zip .cache\bin }
Need "uv" (Test-Path $uv)
if (-not (Test-Path $py)) { & $uv venv -q --python 3.12 .venv }
for ($i = 0; $i -lt 4; $i++) { & $uv pip install -q --python $py torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 2>&1 | Out-Null; if ($LASTEXITCODE -eq 0) { break }; Say "torch download cut, trying again"; Start-Sleep 10 }; Need "torch" ($LASTEXITCODE -eq 0)
& $uv pip install -q --python $py transformers==5.27.1 peft==0.22.0 bitsandbytes==0.51.0 accelerate safetensors 2>&1 | Out-Null; Need "libraries" ($LASTEXITCODE -eq 0)
& $py -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False); x = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16); print((x @ x).isfinite().all().item())"; Need "BF16 on the card" ($LASTEXITCODE -eq 0)
function Model($repo, $rev) { & $py -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2])" $repo $rev 2>&1 | Out-Null; Need $repo ($LASTEXITCODE -eq 0) }
Model "Qwen/Qwen3-0.6B" "c1899de289a04d12100db370d81485cdf75e47ca"
if ($Teacher) { Model "sergiogmn/juan-mini-4b" "2a14ef278055fbc91a0d1b7e11864040f17bd863"; Model "Qwen/Qwen3-4B-Instruct-2507" "cdbee75f17c01a7cc42f958dc650907174af0554" }
if ($Generate) {
    $b = "https://github.com/ggml-org/llama.cpp/releases/download/b13876"
    if (-not (Test-Path .cache\llama\bin\llama-server.exe)) { foreach ($z in "llama-b13876-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip") { curl.exe -sfL -o .cache\$z $b/$z; Expand-Archive -Force .cache\$z .cache\llama\bin } }
    Need "llama.cpp" (Test-Path .cache\llama\bin\llama-server.exe)
    $f = ".cache\llama\q5.gguf"; $size = 2889514080
    if (-not (Test-Path $f) -or (Get-Item $f).Length -ne $size) { curl.exe -sfL -C - -o $f "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q5_K_M.gguf" }
    Need "4B writer" ((Get-Item $f).Length -eq $size)
}
Say "SETUP DONE"
