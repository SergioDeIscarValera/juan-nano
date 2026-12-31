"""Score a model on the 811-question benchmark, raw and with its frozen calibration."""
import argparse, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *

p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--limit", type=int); p.add_argument("--out"); p.add_argument("--data", default=EVAL, help="benchmark .json or chat rows .jsonl"); p.add_argument("--max-tokens", type=int, default=16384); a = p.parse_args()
dev, dt = device_dtype(); rev = STUDENT_REV if a.model == STUDENT else None; tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
model = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=dt).to(dev).eval()
ex = encode(load_rows(a.data)[:a.limit], tok, 4096); lg = label_logits(model, ex, dev, a.max_tokens)
rep = {"model": a.model, "data": a.data, "raw": metrics(ex, lg)}; cal = f"{a.model}/calibration.json"
if os.path.exists(cal): rep["calibrated"] = metrics(ex, lg, json.load(open(cal))["temperature_by_family"])
print(json.dumps(rep, indent=1))
if a.out: json.dump(rep, open(a.out, "w"), indent=1)
