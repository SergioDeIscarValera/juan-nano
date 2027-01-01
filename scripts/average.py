"""Average several LoRA adapters trained from the same base into one merged model of the same size, with no extra cost at run time.
Works tensor by tensor from the files, so it needs neither a GPU nor much memory."""
import argparse, json, os, re, shutil
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from common import STUDENT, STUDENT_REV

p = argparse.ArgumentParser(); p.add_argument("adapters", nargs="+"); p.add_argument("--out", required=True); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
base = snapshot_download(STUDENT, revision=STUDENT_REV, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"]); deltas = []
for f in a.adapters:
    c = json.load(open(f"{f}/adapter_config.json")); assert not c.get("use_rslora") and not c.get("use_dora") and c["bias"] == "none", f
    deltas.append((c["lora_alpha"] / c["r"], {k.removeprefix("base_model.model."): v for k, v in ((k, t) for h in [safe_open(f"{f}/adapter_model.safetensors", "pt")] for k in h.keys() for t in [h.get_tensor(k)])}))
out, used = {}, set()
with safe_open(f"{base}/model.safetensors", "pt") as h:
    for k in h.keys():
        if k == "lm_head.weight": continue  # tied to the embeddings
        w = h.get_tensor(k).float(); m = k.removesuffix(".weight")
        for s, d in deltas:
            if f"{m}.lora_A.weight" in d: w += d[f"{m}.lora_B.weight"].float() @ d[f"{m}.lora_A.weight"].float() * s / len(deltas); used.add(m)
        out[k] = w.to(torch.bfloat16)
want = {re.sub(r"\.lora_[AB]\.weight$", "", k) for _, d in deltas for k in d}; assert used == want, want - used
save_file(out, f"{a.out}/model.safetensors", metadata={"format": "pt"})
for f in os.listdir(base):
    if not f.endswith(".safetensors") and f != "model.safetensors.index.json" and os.path.isfile(f"{base}/{f}"): shutil.copy(f"{base}/{f}", a.out)
c = json.load(open(f"{a.out}/config.json")); c["dtype"] = c["torch_dtype"] = "bfloat16"; json.dump(c, open(f"{a.out}/config.json", "w"), indent=1); print("AVERAGED", len(deltas), "adapters into", len(out), "tensors,", len(used), "changed")
