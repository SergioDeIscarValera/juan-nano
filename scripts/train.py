"""Distil into Qwen3-0.6B: KL to the teacher's label distribution + CE on the gold label over the whole vocabulary."""
import argparse, json, math, os, random, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *

p = argparse.ArgumentParser(); p.add_argument("--student", default=STUDENT); p.add_argument("--data", default="data"); p.add_argument("--out", default="out/juan-nano")
p.add_argument("--epochs", type=int, default=3); p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--batch-tokens", type=int, default=8192)
p.add_argument("--kd", type=float, default=0.5, help="weight of the teacher term"); p.add_argument("--temp", type=float, default=2.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--trust-teacher", action="store_true", help="imitate the teacher even on rows it gets wrong")
p.add_argument("--lora", type=int, default=0, help="rank; 0 trains every layer; the tied embeddings stay frozen")
p.add_argument("--no-checkpoint", action="store_true", help="with LoRA: keep activations in memory; same result, faster, needs more VRAM")
a = p.parse_args(); dev, dt = device_dtype(); torch.manual_seed(a.seed); rng = random.Random(a.seed)
rev = STUDENT_REV if a.student == STUDENT else None
tok = AutoTokenizer.from_pretrained(a.student, revision=rev)
model = AutoModelForCausalLM.from_pretrained(a.student, revision=rev, dtype=dt if a.lora else torch.float32).to(dev)
if a.lora:
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=a.lora, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if not a.no_checkpoint: model.enable_input_require_grads(); model.gradient_checkpointing_enable()
    model.print_trainable_parameters()
tr, va = (encode(load_rows(f"{a.data}/{s}.teacher.jsonl"), tok) for s in ("train", "val"))
if not a.lora:
    model.get_input_embeddings().weight.requires_grad_(False)
    model.enable_input_require_grads(); model.gradient_checkpointing_enable()
steps = a.epochs * len(batches(tr, a.batch_tokens)); print(f"{len(tr)} train, {len(va)} val, ~{steps} steps", flush=True)
Adam = torch.optim.AdamW
if dev == "cuda" and not a.lora:  # 8-bit optimiser states: full training fits in 8 GB
    from bitsandbytes.optim import AdamW8bit as Adam
opt = Adam([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (0.05 * steps + 1)) * (0.5 + 0.5 * math.cos(math.pi * min(1, s / steps))))
amp = torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda", cache_enabled=bool(a.lora))

def save_bf16(m):
    """Write one BF16 file without the tied output head, as Juan's dense loader expects."""
    m.save_pretrained(a.out, max_shard_size="40GB", state_dict={k: v.to(torch.bfloat16) for k, v in m.state_dict().items()
                                                               if not (k == "lm_head.weight" and m.config.tie_word_embeddings)})
    c = json.load(open(f"{a.out}/config.json")); c["dtype"] = c["torch_dtype"] = "bfloat16"
    json.dump(c, open(f"{a.out}/config.json", "w"), indent=1)

def evaluate():
    model.eval()
    with amp: l = label_logits(model, va, dev, a.batch_tokens * 2)
    model.train(); return l

print("val before:", json.dumps(metrics(va, evaluate())), flush=True)
best, step, t0 = 1e9, 0, time.time(); model.train()
for ep in range(a.epochs):
    for b in batches(tr, a.batch_tokens, rng):
        ex = [tr[i] for i in b]
        with amp: full, v, m = forward(model, ex, dev)
        s = full.gather(1, v).masked_fill(~m, -1e9)
        t = torch.full_like(s, -1e9)
        for i, e in enumerate(ex): t[i, :len(e["teacher"])] = torch.tensor(e["teacher"], device=t.device)
        gold = torch.tensor([e["valid"][e["gold"]] for e in ex], device=dev)
        kd = F.kl_div(F.log_softmax(s / a.temp, 1), F.softmax(t / a.temp, 1), reduction="none").sum(1) * a.temp ** 2
        ce = F.cross_entropy(full, gold, reduction="none")
        # a teacher that misses the right answer has nothing to teach on that row
        right = torch.tensor([e["teacher"][e["gold"]] == max(e["teacher"]) for e in ex], device=dev)
        w = a.kd * (torch.ones_like(kd) if a.trust_teacher else right.float())
        (w * kd + (1 - w) * ce).mean().backward(); kd, ce = kd.mean().item(), ce.mean().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 50 == 0 or step == 1: print(f"step {step} kd {kd:.4f} ce {ce:.4f} {time.time()-t0:.0f}s" + (f" vram {torch.cuda.max_memory_allocated()/2**30:.2f}GB" if dev == "cuda" else ""), flush=True)
    lg = evaluate(); r = metrics(va, lg); print(f"epoch {ep+1} val:", json.dumps(r), flush=True)
    if r["nll"] < best:
        best = r["nll"]; temps = fit_temps(va, lg); os.makedirs(a.out, exist_ok=True)
        if a.lora: model.save_pretrained(f"{a.out}/adapter")
        else: save_bf16(model)
        tok.save_pretrained(a.out)
        json.dump({"tag": "juan_nano", "model": "juan-nano", "temperature_by_family": temps, "val": metrics(va, lg, temps)}, open(f"{a.out}/calibration.json", "w"), indent=1)

if a.lora:  # merge the best adapter in float32, away from the GPU, then round once to BF16
    from peft import PeftModel
    del model, opt
    base = AutoModelForCausalLM.from_pretrained(a.student, revision=rev, dtype=torch.float32)
    save_bf16(PeftModel.from_pretrained(base, f"{a.out}/adapter").merge_and_unload(safe_merge=True))
