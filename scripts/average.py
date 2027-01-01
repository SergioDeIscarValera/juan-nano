"""Average several LoRA adapters trained from the same base: one merged model of the same size, no extra cost at run time."""
import argparse, json, os
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import STUDENT, STUDENT_REV, device_dtype

p = argparse.ArgumentParser(); p.add_argument("adapters", nargs="+"); p.add_argument("--out", required=True); a = p.parse_args(); dev, _ = device_dtype()
base = lambda: AutoModelForCausalLM.from_pretrained(STUDENT, revision=STUDENT_REV, dtype=torch.float32, device_map={"": 0} if dev == "cuda" else None)
mean = None
for f in a.adapters:
    sd = {k: v.detach().cpu() / len(a.adapters) for k, v in PeftModel.from_pretrained(base(), f).merge_and_unload(safe_merge=True).state_dict().items() if k != "lm_head.weight"}
    mean = sd if mean is None else {k: mean[k] + sd[k] for k in mean}
m = base(); missing = m.load_state_dict(mean, strict=False); assert set(missing.missing_keys) <= {"lm_head.weight"} and not missing.unexpected_keys, missing
m.tie_weights(); os.makedirs(a.out, exist_ok=True)
m.save_pretrained(a.out, max_shard_size="40GB", state_dict={k: v.to(torch.bfloat16) for k, v in m.state_dict().items() if k != "lm_head.weight"})
c = json.load(open(f"{a.out}/config.json")); c["dtype"] = c["torch_dtype"] = "bfloat16"; json.dump(c, open(f"{a.out}/config.json", "w"), indent=1)
AutoTokenizer.from_pretrained(STUDENT, revision=STUDENT_REV).save_pretrained(a.out); print("AVERAGED", len(a.adapters))
