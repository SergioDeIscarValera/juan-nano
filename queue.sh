#!/usr/bin/env bash
# Linux job queue: train each job of a file ("name | arguments of train.py"), judge it on validation and never-seen tasks, keep the adapter.
# Usage: PY=venv/bin/python PAUSE=300 ./queue.sh jobs.txt   Stops at 91 °C held for a minute, or with less than 6 GB of free disk.
cd "$(dirname "$0")"; mkdir -p out/ab; PY=${PY:-.venv/bin/python}; LOG=out/ab.log
nvidia-smi > /dev/null 2>&1 || { echo "the NVIDIA card does not answer: nothing started" >&2; exit 7; }  # otherwise training would fall back to the CPU
export PYTHONPATH=scripts PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
say() { echo "== $* $(date +%FT%T)" >> $LOG; }
done_=(); ref=
while IFS='|' read -r -u 3 name args; do
    name=$(xargs <<<"$name"); [ -z "$name" ] && continue; out=out/ab/$name; ref=${ref:-$name}
    if [ ! -f "$out/done" ]; then
        [ "$(df --output=avail -B1G . | tail -1)" -lt 6 ] && { say "STOP exit 9 disk almost full"; exit 9; }
        say "$name"; $PY scripts/train.py --out "$out" --epochs 1 --batch-tokens 4096 $args >> $LOG 2>&1 & pid=$!; hot=0; max=0
        while kill -0 $pid 2>/dev/null; do
            t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -gt "$max" ] && max=$t
            [ "$t" -ge 91 ] && hot=$((hot + 1)) || hot=0
            [ $hot -ge 4 ] && { kill $pid; say "STOP exit 8 too hot: $t C"; exit 8; }
            sleep 15
        done
        wait $pid; code=$?; say "$name exit $code, peak $max C"; [ $code -ne 0 ] && continue
    fi
    done_+=("$name=$out")
    if $PY scripts/compare.py "${done_[@]}" --ref "$ref" --sets val=data-v2/val.strict.jsonl unseen=data-v2/ood.strict.jsonl --out out/ab.json > out/ab-compare.log 2>&1; then
        touch "$out/done"; rm -f "$out/model.safetensors"; say "judged $name exit 0"  # the merged model can be rebuilt from the adapter
    else say "judged $name exit 1"; fi
    sleep "${PAUSE:-0}"
done 3< "$1"
say "QUEUE DONE"
