#!/usr/bin/env bash
# Full distillation on a GPU host (CUDA or ROCm build of torch). To use the original v4 data,
# put its train.jsonl and val.jsonl in data/ first; otherwise a public set is built.
set -euo pipefail; cd "$(dirname "$0")"; export PYTHONPATH=scripts USE_HUB_KERNELS=NO; mkdir -p out
[ -d vendor/juan ] || git clone https://github.com/GodGMN/juan.git vendor/juan
echo "86c5a627b0331d8be6ef028f51552c8ec5d3c87b6fa68e0cacdb7552e9bff2c5  vendor/juan/bench/eval_ood_811.json" | sha256sum -c -
[ -f data/train.jsonl ] || python scripts/build_data.py
LABEL=() TRAIN=() EVAL=()
VRAM=$(python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory >> 20)")
if [ "$VRAM" -lt 15000 ]; then  # small card: quantised teacher, LoRA student
  BITS=4; TOK=2048; [ "$VRAM" -ge 7000 ] && BITS=8 && TOK=4096
  LABEL=(--bits $BITS --max-tokens 4096); TRAIN=(--lora 32 --lr 2e-4 --batch-tokens $TOK); EVAL=(--max-tokens 4096)
fi
echo "VRAM ${VRAM} MB | teacher: ${LABEL[*]:-bf16} | student: ${TRAIN[*]:-full}"
[ -f data/train.teacher.jsonl ] || python scripts/label.py data/val.jsonl data/train.jsonl "${LABEL[@]}"
python scripts/evaluate.py Qwen/Qwen3-0.6B "${EVAL[@]}" --out out/base-811.json
python scripts/train.py "${TRAIN[@]}"
python scripts/evaluate.py out/juan-nano "${EVAL[@]}" --out out/juan-nano-811.json
