"""v2, step 1: gather varied decision tasks from public TRAIN splits as language-neutral specs.
Rows with `tr` are English and will be translated to Spanish by translate.py."""
import argparse, collections, json, os, random, re
from datasets import load_dataset

p = argparse.ArgumentParser(); p.add_argument("--scale", type=float, default=1.0); p.add_argument("--out", default="data-v2"); a = p.parse_args()
R = random.Random(20270101); rows = []; count = collections.Counter()
HELD_OUT = {"clinc", "arc", "sib200"}  # whole families kept out of training to measure generalisation

def take(name, cfg, n, keep=None, seed=11):
    k = 0
    for r in load_dataset(name, cfg, split="train").shuffle(seed=seed):
        if keep and not keep(r): continue
        yield r; k += 1
        if k >= max(4, int(n * a.scale)): return

def add(task, lang, ctx, q, gold, choices=None, abstain=False, tr=False):
    """gold: True / False / None (= ?) for yes-no questions; the right choice, or None, for lists."""
    rows.append(dict(task=task, lang=lang, ctx=ctx, q=q, gold=gold, choices=choices, abstain=abstain, tr=tr)); count[task, "es" if tr else lang] += 1

def split(n_en, n_es, gen):
    """The first n_en rows stay in English, the rest are to be translated, so no text appears in both languages."""
    cut = int(n_en * a.scale)
    for i, r in enumerate(gen): yield r, i >= cut

def options(names, gold, lo=2, hi=9):
    """A random option list; one time in five the right one is missing and `?` is the answer."""
    k = R.randint(lo, min(hi, len(names))); o = R.sample([x for x in names if x != gold], k - 1) + [gold]; R.shuffle(o)
    if R.random() < .2 and k > 2: o.remove(gold); return o, None, True
    return o, gold, R.random() < .4

def label_task(task, lang, tr, text, gold, names, qs, yn):
    """One text, one label set: either pick from a list or confirm a single label."""
    if R.random() < .3:
        yes = R.random() < .5; shown = gold if yes else R.choice([x for x in names if x != gold])
        add(task, lang, text, R.choice(yn).format(shown), yes, tr=tr)
    else:
        o, g, ab = options(names, gold); add(task, lang, text, R.choice(qs), g, o, ab, tr)

NLI = ["Does it necessarily follow from the text that: {}", "According to the text, is this true? {}", "Can we conclude the following from the text? {}", "Does the text support this statement? {}"]
for name, task, en, es in (("nyu-mll/multi_nli", "mnli", 5000, 6000), ("alisawuffles/WANLI", "wanli", 5000, 8000)):
    lab = {0: True, 1: None, 2: False, "entailment": True, "neutral": None, "contradiction": False}
    for r, tr in split(en, es, take(name, None, en + es, lambda r: (r.get("label", r.get("gold"))) in lab)):
        add(task, "en", r["premise"], R.choice(NLI).format(r["hypothesis"]), lab[r.get("label", r.get("gold"))], abstain=True, tr=tr)
for r, tr in split(5000, 3000, take("google/boolq", None, 8000)):
    q = r["question"].rstrip("?") + "?"; add("boolq", "en", r["passage"], q[0].upper() + q[1:] if tr else q, r["answer"], tr=tr)
for r, tr in split(800, 800, take("ChilleD/StrategyQA", None, 1600)):
    add("strategyqa", "en", r["facts"] if R.random() < .4 else "", r["question"], r["answer"], tr=tr)
for r, tr in split(4000, 2500, take("tau/commonsense_qa", None, 6500)):
    o = list(r["choices"]["text"]); g = o[r["choices"]["label"].index(r["answerKey"])]
    if len(set(o)) == len(o):
        R.shuffle(o); drop = R.random() < .1
        if drop: o.remove(g)
        add("commonsense", "en", "", r["question"], None if drop else g, o, drop or R.random() < .2, tr)
for cfg in ("ARC-Easy", "ARC-Challenge"):
    for r, tr in split(150, 150, take("allenai/ai2_arc", cfg, 300)):
        o = list(r["choices"]["text"]); g = o[r["choices"]["label"].index(r["answerKey"])]
        if len(set(o)) == len(o): add("arc", "en", "", r["question"], g, o, tr=tr)
for r, tr in split(3000, 2000, take("tasksource/ruletaker", None, 5000, lambda r: len(r["context"]) < 1500)):
    add("rules", "en", r["context"], R.choice(["Do these facts and rules imply that: {}", "Applying the rules, is this true? {}"]).format(r["question"]), r["label"] == "entailment", tr=tr)
for r, tr in split(1500, 1500, take("rajpurkar/squad_v2", "squad_v2", 3000)):
    add("answerable", "en", r["context"], R.choice(["Does the text contain the answer to: {}", "Can this be answered using only the text? {}"]).format(r["question"]), bool(r["answers"]["text"]), tr=tr)
PQ = {"es": ["¿Significan lo mismo las dos frases?", "¿Dicen lo mismo la frase 1 y la frase 2?", "¿Es la segunda frase una paráfrasis de la primera?"], "en": ["Do both sentences mean the same thing?", "Is the second sentence a paraphrase of the first?"]}
for lang, n in (("es", 3000), ("en", 1200)):
    for r in take("google-research-datasets/paws-x", lang, n): add("paraphrase", lang, f"1) {r['sentence1']} 2) {r['sentence2']}", R.choice(PQ[lang]), bool(int(r["label"])))

IQ = {"es": ["¿Qué intención tiene el usuario?", "¿Qué quiere hacer la persona?", "¿A qué acción corresponde este mensaje?", "Clasifica la petición."], "en": ["What is the user's intent?", "What does the person want to do?", "Which action matches this message?", "Classify the request."]}
IY = {"es": ["¿La intención del usuario es «{}»?", "¿Este mensaje corresponde a «{}»?"], "en": ['Is the user\'s intent "{}"?', 'Does this message match "{}"?']}
TQ = {"es": ["¿De qué trata el texto?", "¿A qué categoría pertenece?", "Elige el tema que mejor encaja.", "¿En qué sección lo archivarías?"], "en": ["What is the text about?", "Which category does it belong to?", "Pick the best matching topic.", "Which section should this be filed under?"]}
TY = {"es": ["¿El texto trata sobre «{}»?", "¿Pertenece a la categoría «{}»?"], "en": ['Is the text about "{}"?', 'Does it belong to the category "{}"?']}
sp = lambda s: re.sub(r"[_\s]+", " ", s).strip().lower()
MI = {l: sorted({sp(x) for x in load_dataset("mteb/amazon_massive_intent", l, split="train").unique("label_text")}) for l in ("es", "en")}
for lang, n in (("es", 5000), ("en", 2000)):
    for r in take("mteb/amazon_massive_intent", lang, n): label_task("intent", lang, False, r["text"], sp(r["label_text"]), MI[lang], IQ[lang], IY[lang])
    names = sorted({sp(x) for x in load_dataset("mteb/amazon_massive_scenario", lang, split="train").unique("label_text")})
    for r in take("mteb/amazon_massive_scenario", lang, n // 3, seed=29): label_task("scenario", lang, False, r["text"], sp(r["label_text"]), names, TQ[lang], TY[lang])
def cls(task, name, cfg, text, label, en, es, qs, yn, fix=sp):
    d = load_dataset(name, cfg, split="train"); f = d.features[label]
    get = (lambda v: fix(f.names[v])) if hasattr(f, "names") else (lambda v: fix(str(v)))
    names = sorted({get(v) for v in d.unique(label)} - {"oos"})
    for r, tr in split(en, es, take(name, cfg, en + es)):
        g, t = get(r[label]), re.sub(r"\{\{(.*?)\}\}", lambda m: str(R.randint(1000, 99999)) if "umber" in m[1] else "Ana Ruiz" if "ame" in m[1] else m[1].lower(), r[text])
        if g == "oos": add(task, "en", t, R.choice(qs), None, R.sample(names, R.randint(3, 9)), True, tr)
        else: label_task(task, "en", tr, t, g, names, qs, yn)
camel = lambda s: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).lower()
B = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
cls("banking", "PolyAI/banking77", None, "text", "label", 1500, 3000, IQ["en"], IY["en"])
cls("support_intent", B, None, "instruction", "intent", 1000, 2500, ["What does the customer need?", "Which procedure should be started?", *IQ["en"]], IY["en"])
cls("support_area", B, None, "instruction", "category", 700, 1500, ["Which team should handle this message?", "Which department does this belong to?"], ['Should the "{}" team handle this message?'])
cls("topic", "fancyzhx/dbpedia_14", None, "content", "label", 2500, 2500, TQ["en"], TY["en"], camel)
cls("clinc", "clinc/clinc_oos", "plus", "text", "intent", 200, 200, IQ["en"], IY["en"])
for lang, cfg in (("es", "spa_Latn"), ("en", "eng_Latn")):
    ES = {"science/technology": "ciencia y tecnología", "travel": "viajes", "politics": "política", "sports": "deportes", "health": "salud", "entertainment": "entretenimiento", "geography": "geografía"}
    for r in take("Davlan/sib200", cfg, 200): label_task("sib200", lang, False, r["text"], ES[r["category"]] if lang == "es" else r["category"], list(ES.values() if lang == "es" else ES), TQ[lang], TY[lang])

os.makedirs(a.out, exist_ok=True)
with open(f"{a.out}/spec.jsonl", "w") as h:
    for r in rows: h.write(json.dumps({**r, "held_out": r["task"] in HELD_OUT}, ensure_ascii=False) + "\n")
for (t, l), n in sorted(count.items()): print(f"{t:16}{l} {n}")
print("total", len(rows), "to translate", sum(r["tr"] for r in rows), "held out", sum(r["task"] in HELD_OUT for r in rows))
