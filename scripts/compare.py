"""Judge several models on the same rows: accuracy with 95% intervals, and paired differences against a reference.
Per-row answers are cached in out/preds, so adding a model later does not rerun the others."""
import argparse, collections, gc, json, os, re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *

p = argparse.ArgumentParser(); p.add_argument("models", nargs="+", help="name=path; path may be `teacher`"); p.add_argument("--ref", required=True)
p.add_argument("--sets", nargs="+", default=[f"exam={EVAL}", "val=data-v2/val.strict.jsonl", "unseen=data-v2/ood.strict.jsonl"])
p.add_argument("--max-tokens", type=int, default=4096); p.add_argument("--limit", type=int); p.add_argument("--out", default="out/compare.json"); a = p.parse_args()
dev, dt = device_dtype(); os.makedirs("out/preds", exist_ok=True); R = np.random.default_rng(0)
sets = {k: load_rows(v)[:a.limit] for k, v in (s.split("=", 1) for s in a.sets)}; hits, info = collections.defaultdict(dict), {}

def load(path):
    if os.path.exists(f"{path}/adapter_config.json"):  # a bare adapter: merge in float32 on the device, then round to BF16
        from peft import PeftModel
        m = AutoModelForCausalLM.from_pretrained(STUDENT, revision=STUDENT_REV, dtype=torch.float32, device_map={"": 0} if dev == "cuda" else None)
        return AutoTokenizer.from_pretrained(STUDENT, revision=STUDENT_REV), PeftModel.from_pretrained(m, path).merge_and_unload(safe_merge=True).to(dt).eval()
    if path != "teacher":
        rev = STUDENT_REV if path == STUDENT else None
        return AutoTokenizer.from_pretrained(path, revision=rev), AutoModelForCausalLM.from_pretrained(path, revision=rev, dtype=dt).to(dev).eval()
    from peft import PeftModel
    from transformers import BitsAndBytesConfig
    m = AutoModelForCausalLM.from_pretrained(TEACHER, revision=TEACHER_REV, dtype=dt, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    return AutoTokenizer.from_pretrained(TEACHER, revision=TEACHER_REV), PeftModel.from_pretrained(m, ADAPTER, revision=ADAPTER_REV).eval()

for spec in a.models:
    name, path = spec.split("=", 1); model = None
    for k, rows in sets.items():
        f = f"out/preds/{name}.{k}.json"; sig = [r["user"][-80:] for r in rows]
        c = json.load(open(f)) if os.path.exists(f) else None
        if not c or c["sig"] != sig or c["path"] != path:
            if model is None: tok, model = load(path)
            ex = encode(rows, tok, 4096); assert len(ex) == len(rows), "every model must answer every row"
            c = {"path": path, "sig": sig, "logits": label_logits(model, ex, dev, a.max_tokens), "gold": [e["gold"] for e in ex]}
            json.dump(c, open(f, "w"))
        hits[k][name] = np.array([int(np.argmax(l)) == g for l, g in zip(c["logits"], c["gold"])]); info[k] = [r["task"] for r in rows]
    model = None; gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None

rep = {}
for k, h in hits.items():
    n = len(info[k]); boot = R.integers(0, n, (4000, n)); ref = h[a.ref]; rep[k] = {"n": n}; print(f"\n== {k} ({n} questions)")
    for name, x in h.items():
        lo, hi = np.percentile(x[boot].mean(1), [2.5, 97.5]) * 100; d = (x.astype(int) - ref)[boot].mean(1) * 100; dl, dh = np.percentile(d, [2.5, 97.5])
        only, lost = int((x & ~ref).sum()), int((~x & ref).sum())
        verdict = "reference" if name == a.ref else "better" if dl > 0 else "worse" if dh < 0 else "no proven difference"
        rep[k][name] = {"correct": int(x.sum()), "accuracy": round(x.mean() * 100, 1), "ci95": [round(lo, 1), round(hi, 1)], "diff_ci95": [round(dl, 1), round(dh, 1)], "wins": only, "losses": lost, "verdict": verdict,
                        "by_task": {t: f"{int(x[[i for i, u in enumerate(info[k]) if u == t]].sum())}/{info[k].count(t)}" for t in dict.fromkeys(info[k])}}
        print(f"{name:12} {x.sum():5}/{n} {x.mean()*100:5.1f}% [{lo:.1f}, {hi:.1f}]  vs {a.ref}: {(x.mean()-ref.mean())*100:+.1f} [{dl:+.1f}, {dh:+.1f}] {verdict}")
json.dump(rep, open(a.out, "w"), indent=1); print("COMPARE DONE")
