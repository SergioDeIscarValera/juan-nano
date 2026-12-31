"""Shared prompt layout and scoring. Mirrors Juan's src/prompt.blood (Qwen3 dense)."""
import json, re
import torch

TEACHER = "Qwen/Qwen3-4B-Instruct-2507"
TEACHER_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER = "sergiogmn/juan-mini-4b"
ADAPTER_REV = "2a14ef278055fbc91a0d1b7e11864040f17bd863"
STUDENT = "Qwen/Qwen3-0.6B"
STUDENT_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
EVAL = "vendor/juan/bench/eval_ood_811.json"
SYS = {"es": "Eres un motor de decisiones. Responde exactamente un único token de las opciones permitidas.",
       "en": "You are a decision engine. Reply with exactly one token from the allowed options."}


def user_prompt(lang, context, question, choices=None, abstain=False):
    es = lang == "es"
    s = f"{'Contexto' if es else 'Context'}: {context}\n\n" if context else ""
    s += f"{'Pregunta' if es else 'Question'}: {question}\n"
    if choices is None:
        s += "Opciones: SI, NO" if es else "Options: YES, NO"
        if abstain:
            s += (", ? (usa ? si falta información, es ambiguo o no aplica)" if es
                  else ", ? (use ? if information is missing, ambiguous, or none applies)")
        return s
    s += ("Opciones:\n" if es else "Options:\n") + "\n".join(f"{'ABCDEFGHIJ'[i]}) {c}" for i, c in enumerate(choices))
    if abstain:
        s += ("\n?) Ninguna de las anteriores o falta información" if es
              else "\n?) None of the above or insufficient information")
    return s


def valid_tokens(user):
    """Read the allowed labels from the option block, which is always the end of the prompt."""
    last = user.rsplit("\n", 1)[-1]
    m = re.match(r"(?:Opciones|Options): (SI|YES), NO(, \?)?", last)
    if m:
        return [m[1], "NO"] + (["?"] if m[2] else [])
    if re.match(r"(?:Opciones|Options): 1, 2, 3, 4, 5", last):
        return list("12345")
    block = re.split(r"\n(?:Opciones|Options):\n", user)[-1]
    return re.findall(r"^([A-J?])\) ", block, re.M)


def load_rows(path):
    """Accept the 811 benchmark (.json) or chat rows with `messages` (.jsonl)."""
    if path.endswith(".json"):
        return [{"system": SYS[r["lang"]], "user": r["prompt"], "answer": r["expected"], "task": r["task"]}
                for r in json.load(open(path))]
    out = []
    for line in open(path):
        r = json.loads(line)
        if "messages" in r:
            m = {x["role"]: x["content"] for x in r["messages"]}
            r = {"system": m["system"], "user": m["user"], "answer": m["assistant"].strip(),
                 "task": r.get("task", "?"), **({"teacher": r["teacher"]} if "teacher" in r else {})}
        out.append(r)
    return out


def encode(rows, tok, max_len=1024):
    out = []
    for r in rows:
        text = f"<|im_start|>system\n{r['system']}<|im_end|>\n<|im_start|>user\n{r['user']}<|im_end|>\n<|im_start|>assistant\n"
        ids, valid = tok.encode(text, add_special_tokens=False), valid_tokens(r["user"])
        if len(ids) > max_len or r["answer"] not in valid:
            continue
        vid = [tok.encode(v, add_special_tokens=False) for v in valid]
        assert all(len(v) == 1 for v in vid), valid
        out.append({**r, "ids": ids, "valid": [v[0] for v in vid], "gold": valid.index(r["answer"]),
                    "family": "choice" if "A" in valid else "binary"})
    return out


def batches(ex, max_tokens, rng=None):
    """Length-bucketed batches; shuffled when an rng is given."""
    order = sorted(range(len(ex)), key=lambda i: len(ex[i]["ids"]) + (rng.random() * 20 if rng else 0))
    out, cur = [], []
    for i in order:
        if cur and len(ex[i]["ids"]) * (len(cur) + 1) > max_tokens:
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    if rng:
        rng.shuffle(out)
    return out


def forward(model, ex, device):
    """Left-padded forward. Returns full last-position logits and the padded valid-label ids and mask."""
    w = max(len(e["ids"]) for e in ex); k = max(len(e["valid"]) for e in ex)
    x = torch.zeros(len(ex), w, dtype=torch.long); a = torch.zeros_like(x)
    v = torch.zeros(len(ex), k, dtype=torch.long); m = torch.zeros(len(ex), k, dtype=torch.bool)
    for i, e in enumerate(ex):
        x[i, w - len(e["ids"]):] = torch.tensor(e["ids"]); a[i, w - len(e["ids"]):] = 1
        v[i, :len(e["valid"])] = torch.tensor(e["valid"]); m[i, :len(e["valid"])] = True
    full = model(input_ids=x.to(device), attention_mask=a.to(device), logits_to_keep=1, use_cache=False).logits[:, -1].float()
    return full, v.to(device), m.to(device)


@torch.no_grad()
def label_logits(model, ex, device, max_tokens=16384):
    out = [None] * len(ex)
    for b in batches(ex, max_tokens):
        full, v, m = forward(model, [ex[i] for i in b], device)
        g = full.gather(1, v).cpu()
        for j, i in enumerate(b):
            out[i] = g[j, :len(ex[i]["valid"])].tolist()
    return out


def metrics(ex, logits, temps=None):
    rows = []
    for e, l in zip(ex, logits):
        p = torch.softmax(torch.tensor(l) / (temps or {}).get(e["family"], 1.0), 0)
        rows.append((e["task"], float(p.max()), int(p.argmax()) == e["gold"], -float(torch.log(p[e["gold"]] + 1e-12))))
    ece = 0
    for b in range(10):
        s = [r for r in rows if b / 10 < r[1] <= (b + 1) / 10]
        ece += abs(sum(r[1] for r in s) - sum(r[2] for r in s)) / len(rows)
    tasks = {t: [r[2] for r in rows if r[0] == t] for t in dict.fromkeys(r[0] for r in rows)}
    return {"n": len(rows), "correct": sum(r[2] for r in rows), "accuracy": round(sum(r[2] for r in rows) / len(rows), 4),
            "nll": round(sum(r[3] for r in rows) / len(rows), 4), "ece": round(ece, 4),
            "by_task": {t: f"{sum(c)}/{len(c)}" for t, c in tasks.items()}}


def fit_temps(ex, logits):
    out = {}
    for fam in ("binary", "choice"):
        s = [(torch.tensor(l), e["gold"]) for e, l in zip(ex, logits) if e["family"] == fam]
        grid = [0.3 * 1.03 ** i for i in range(120)]
        out[fam] = round(min(grid, key=lambda t: sum(-float(torch.log_softmax(l / t, 0)[g]) for l, g in s)), 4) if s else 1.0
    return out


def device_dtype():
    if torch.cuda.is_available():  # also true for ROCm builds
        return "cuda", torch.bfloat16
    return "cpu", torch.float32
