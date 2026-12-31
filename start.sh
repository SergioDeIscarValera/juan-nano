#!/usr/bin/env bash
# One command for WSL2 (Ubuntu) or Linux with an NVIDIA card: install, distil, pack the result.
set -euo pipefail; cd "$(dirname "$0")"; mkdir -p out
command -v nvidia-smi >/dev/null || { echo "No NVIDIA GPU visible here. Update the Windows NVIDIA driver, then run: wsl --shutdown"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
. .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; x = torch.ones(8, 8, device='cuda', dtype=torch.bfloat16); print('GPU OK', torch.__version__, torch.cuda.get_device_name(0), float((x @ x).sum()))"
./run.sh 2>&1 | tee out/run.log
tar czf juan-nano-result.tar.gz out/run.log out/base-811.json out/juan-nano-811.json out/juan-nano
echo "DONE: $(pwd)/juan-nano-result.tar.gz"
