"""Teacher pass: store juan-mini-4b's logits over the allowed labels of every row."""
import argparse, json
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *

p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--base", default=TEACHER)
p.add_argument("--adapter", default=ADAPTER); p.add_argument("--limit", type=int); p.add_argument("--max-tokens", type=int, default=16384)
p.add_argument("--bits", type=int, choices=(4, 8, 16), default=16)
p.add_argument("--min-correct", type=int, default=620, help="stop if the teacher scores less than this on the 811 (published: 634)")
a = p.parse_args(); dev, dt = device_dtype(); hub = a.base == TEACHER
tok = AutoTokenizer.from_pretrained(a.base, revision=TEACHER_REV if hub else None)
kw = {"revision": TEACHER_REV if hub else None, "dtype": dt}
if a.bits < 16:
    from transformers import BitsAndBytesConfig
    kw |= {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(load_in_8bit=True) if a.bits == 8 else
           BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)}
model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
if a.bits == 16: model = model.to(dev)
if a.adapter != "none":
    model = PeftModel.from_pretrained(model, a.adapter, revision=ADAPTER_REV if a.adapter == ADAPTER else None)
    if a.bits == 16: model = model.merge_and_unload()  # merging into quantised weights would round the adapter away
model.eval()
if hub and not a.limit:  # the teacher must reproduce its published score before its labels are trusted
    ex = encode(load_rows(EVAL), tok, 4096); r = metrics(ex, label_logits(model, ex, dev, a.max_tokens)); print("teacher on 811:", json.dumps(r), flush=True)
    if r["correct"] < a.min_correct: raise SystemExit(f"STOP: teacher got {r['correct']}/811, below {a.min_correct}. Its labels are not trustworthy.")
for f in a.files:
    ex = encode(load_rows(f)[:a.limit], tok); lg = label_logits(model, ex, dev, a.max_tokens)
    print(f, "teacher vs gold:", json.dumps(metrics(ex, lg)), flush=True)
    with open(f.replace(".jsonl", ".teacher.jsonl"), "w") as h:
        for e, l in zip(ex, lg):
            h.write(json.dumps({k: e[k] for k in ("system", "user", "answer", "task")} | {"teacher": l}, ensure_ascii=False) + "\n")
