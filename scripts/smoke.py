"""End-to-end check on a tiny random Qwen3: label -> train -> save -> reload -> evaluate. Proves plumbing, not quality."""
import json, os, random, runpy, sys, tempfile
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from common import SYS, STUDENT, STUDENT_REV, user_prompt

torch.set_num_threads(4); torch.manual_seed(0); R = random.Random(0)
EXTRA = sys.argv[1:]; d = tempfile.mkdtemp(); tiny = f"{d}/tiny"
Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
    num_key_value_heads=1, head_dim=32, tie_word_embeddings=True, rope_theta=1000000, max_position_embeddings=4096)).save_pretrained(tiny)
AutoTokenizer.from_pretrained(STUDENT, revision=STUDENT_REV).save_pretrained(tiny)
def row():
    yes = R.random() < .5
    if R.random() < .5: u, a = user_prompt("es", "rojo" if yes else "azul", "¿Es rojo?"), "SI" if yes else "NO"
    else: u, a = user_prompt("en", "red" if yes else "blue", "Which colour?", ["red", "blue"], True), "A" if yes else "B"
    return json.dumps({"task": "toy", "messages": [{"role": "system", "content": SYS["es"]}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]})
for f, n in (("train", 400), ("val", 40)): open(f"{d}/{f}.jsonl", "w").write("\n".join(row() for _ in range(n)))
def run(script, *args): sys.argv = [script, *args]; runpy.run_path(f"scripts/{script}", run_name="__main__")
run("label.py", f"{d}/val.jsonl", f"{d}/train.jsonl", "--base", tiny, "--adapter", "none")
run("train.py", "--student", tiny, "--data", d, "--out", f"{d}/out", "--lr", "5e-3", "--batch-tokens", "1024", "--kd", "0.1", "--epochs", "2", *EXTRA)
run("evaluate.py", f"{d}/out", "--limit", "16")
print(sorted(os.listdir(f"{d}/out")))
from transformers import AutoModelForCausalLM
from common import encode, fit_temps, label_logits, load_rows, metrics
with safe_open(f"{d}/out/model.safetensors", "pt") as h:
    keys = list(h.keys()); assert "lm_head.weight" not in keys and {str(h.get_tensor(k).dtype) for k in keys} == {"torch.bfloat16"}
tok = AutoTokenizer.from_pretrained(f"{d}/out"); ex = encode(load_rows(f"{d}/val.teacher.jsonl"), tok)
m = AutoModelForCausalLM.from_pretrained(f"{d}/out", dtype=torch.float32).eval()
got = metrics(ex, label_logits(m, ex, "cpu"), (c := json.load(open(f"{d}/out/calibration.json")))["temperature_by_family"])
print("reloaded", got, "\nsaved   ", c["val"]); assert got["correct"] == c["val"]["correct"] and abs(got["nll"] - c["val"]["nll"]) < 0.02
print("SMOKE OK")
