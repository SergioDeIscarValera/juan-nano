"""Build the transfer set from public TRAIN splits, removing anything that touches the 811 benchmark."""
import argparse, collections, json, os, random, re, unicodedata
from datasets import load_dataset
from common import EVAL, SYS, user_prompt

p = argparse.ArgumentParser(); p.add_argument("--per-source", type=int, default=5000); p.add_argument("--out", default="data")
p.add_argument("--with-nc", action="store_true", help="add XNLI and AG News, which are for non-commercial use")
a = p.parse_args(); R = random.Random(20261231)
norm = lambda s: re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).lower()).strip()
bench = set()
for r in json.load(open(EVAL)):
    bench.add(norm(r["context"]) or norm(r["question"]))
    bench.add(norm(r["question"].split("que: ")[-1]) if r["task"] == "xnli_es_3way" else
              norm(r["question"]) if r["task"] in ("strategyqa_bin", "boolq_bin") else "")
bench.discard("")
rows, dropped = [], collections.Counter()

def add(task, lang, ctx, q, ans, choices=None, abstain=False, keys=()):
    if any(norm(k) in bench for k in keys):
        dropped[task] += 1; return
    rows.append({"keys": sorted({norm(k) for k in (*keys, ctx) if norm(k)} or {norm(q)}), "task": task, "messages": [{"role": "system", "content": SYS[lang]},
        {"role": "user", "content": user_prompt(lang, ctx, q, choices, abstain)}, {"role": "assistant", "content": ans}]})

def take(name, cfg=None, n=a.per_source, keep=None):
    d = load_dataset(name, cfg, split="train").shuffle(seed=7)
    k = 0
    for r in d:
        if keep and not keep(r): continue
        yield r; k += 1
        if k >= n: return

def pick(options, gold, drop=0.0):
    """Shuffle the options; with probability `drop` remove the gold one so that `?` is right."""
    o = list(options); R.shuffle(o)
    if R.random() < drop: o.remove(gold); return o, "?"
    return o, "ABCDEFGHIJ"[o.index(gold)]

def nli(lang, name, cfg):
    q = {"es": ["¿Se deduce necesariamente del texto que: {}?", "Según el texto, ¿es cierto que: {}?"],
         "en": ["Does it necessarily follow from the text that: {}?", "According to the text, is it true that: {}?"]}[lang]
    for r in take(name, cfg, a.per_source * (2 if lang == "es" else 1), lambda r: r["label"] in (0, 1, 2)):
        ans = [{"es": "SI", "en": "YES"}[lang], "?", "NO"][r["label"]]
        add(f"nli_{lang}", lang, r["premise"], R.choice(q).format(r["hypothesis"]), ans, abstain=True, keys=(r["premise"], r["hypothesis"]))

if a.with_nc: nli("es", "facebook/xnli", "es")
nli("en", "nyu-mll/multi_nli", None)
for r in take("google/boolq"):
    add("boolq", "en", r["passage"], r["question"].rstrip("?") + "?", "YES" if r["answer"] else "NO", keys=(r["passage"], r["question"]))
for r in take("ChilleD/StrategyQA"):
    add("strategyqa", "en", "", r["question"], "YES" if r["answer"] else "NO", keys=(r["question"],))
    if R.random() < .5:
        add("strategyqa_facts", "en", r["facts"], r["question"], "YES" if r["answer"] else "NO", keys=(r["question"],))
NEWS = ["World", "Sports", "Business", "Science & Technology"]
for r in take("fancyzhx/ag_news", n=a.per_source // 2) if a.with_nc else ():
    ab = R.random() < .3; o, g = pick(NEWS, NEWS[r["label"]], .3 if ab else 0)
    add("news", "en", r["text"], R.choice(["Which news category best matches this article?", "What is this article about?"]), g, o, ab, (r["text"],))
for r in take("tau/commonsense_qa"):
    o = r["choices"]["text"]; g = o[r["choices"]["label"].index(r["answerKey"])]
    if len(set(o)) == len(o):
        ab = R.random() < .3; o, g = pick(o, g, .3 if ab else 0); add("commonsense", "en", "", r["question"], g, o, ab, (r["question"],))
for r in take("rajpurkar/squad_v2", "squad_v2", a.per_source // 2):
    add("answerable", "en", r["context"], f"Does the text contain the answer to: {r['question']}", "YES" if r["answers"]["text"] else "NO", keys=(r["context"],))
for lang in ("es", "en"):
    for r in take("google-research-datasets/paws-x", lang, a.per_source if lang == "es" else a.per_source // 4):
        add(f"paraphrase_{lang}", lang, f"1) {r['sentence1']} 2) {r['sentence2']}",
            {"es": "¿Significan lo mismo las dos frases?", "en": "Do both sentences mean the same thing?"}[lang],
            {"es": "SI", "en": "YES"}[lang] if int(r["label"]) else "NO", keys=(r["sentence1"], r["sentence2"]))
    names = sorted(set(load_dataset("mteb/amazon_massive_intent", lang, split="train")["label_text"]))
    for r in take("mteb/amazon_massive_intent", lang, a.per_source * 2 if lang == "es" else a.per_source // 2):
        k = R.randint(1, 8); o = R.sample([x for x in names if x != r["label_text"]], k) + [r["label_text"]]
        ab = k == 1 or R.random() < .5; o, g = pick(o, r["label_text"], .3 if ab else 0)
        add(f"intent_{lang}", lang, r["text"], {"es": "¿Qué intención tiene el usuario?", "en": "What is the user's intent?"}[lang],
            g, [x.replace("_", " ") for x in o], ab, (r["text"],))

seen, uniq = set(), []
for r in rows:
    k = r["messages"][1]["content"]
    if k not in seen: seen.add(k); uniq.append(r)
R.shuffle(uniq); n = max(1, min(1500, len(uniq) // 15)); os.makedirs(a.out, exist_ok=True)
held = {k for r in uniq[:n] for k in r["keys"]}  # no text or question may sit on both sides of the split
train = [r for r in uniq[n:] if not held & set(r["keys"])]; print("left out of train for sharing text with val:", len(uniq) - n - len(train))
for r in uniq: del r["keys"]
for f, part in (("val", uniq[:n]), ("train", train)):
    with open(f"{a.out}/{f}.jsonl", "w") as h:
        h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    print(f, len(part), dict(collections.Counter(r["task"] for r in part)))
print("dropped for touching the benchmark:", dict(dropped))
