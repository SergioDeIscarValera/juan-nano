"""v3, step 1: knowledge questions from public TRAIN splits, in the spec format of collect.py.
QASC (CC BY 4.0), MedMCQA (Apache 2.0) and HEAD-QA (MIT; exams by the Spanish Ministry of Health, native Spanish)."""
import argparse, collections, json, os, random, re
from datasets import Image, load_dataset

p = argparse.ArgumentParser(); p.add_argument("--out", default="data-know"); p.add_argument("--med", type=int, nargs=2, default=(2500, 0), help="English and Spanish rows of MedMCQA"); a = p.parse_args()
R = random.Random(20270102); rows = []; count = collections.Counter()
CHECK = {"en": "Is the proposed answer correct? {} Proposed answer: {}", "es": "¿Es correcta la respuesta propuesta? {} Respuesta propuesta: {}"}
VAGUE = re.compile(r"\b(all|none|both|any) (of|the)\b|\babove\b|\bbelow\b|\btodas\b|\bninguna\b|\bambas\b|\banterior(es)?\b|\bson (correctas|ciertas|falsas)\b|\b[a-e] (and|y|&) [a-e]\b", re.I)

# MedMCQA lost the letters "rt" in many words ("aery", "hea", "veebral"): rows where putting them back gives a known word are dropped
WORDS = collections.Counter()
LOST = re.compile(r"\b(pa|\w*aoic|\w*veebral?|\w*hypeensi\w*|\w*hyperoph\w*|\w*coico\w*)\b", re.I)
def broken(s): return bool(LOST.search(s)) or any(WORDS[w] < 3 and any(WORDS[w[:i] + "rt" + w[i:]] >= 3 for i in range(1, len(w) + 1)) for w in re.findall(r"[a-z]{2,}", s.lower()))

def add(task, lang, tr, q, options, gold, ctx="", keep=(3, 8)):
    """Mostly option lists; some rows ask to confirm one answer, and in some the right option is missing."""
    options = [re.sub(r"\s+", " ", o).strip() for o in options]; gold = re.sub(r"\s+", " ", gold).strip(); q = re.sub(r"[\s:-]+$", ":", re.sub(r"\s+", " ", q).strip()) if q.rstrip()[-1:] in "-:" else re.sub(r"\s+", " ", q).strip()
    if len({o.lower() for o in options}) < len(options) or not all(options) or any(VAGUE.search(o) for o in options) or len(q) < 12: return
    k = min(len(options), R.randint(*keep)); o = R.sample([x for x in options if x != gold], k - 1) + [gold]; R.shuffle(o); ab = R.random() < .2
    if R.random() < .15:
        yes = R.random() < .5; r = dict(q=CHECK[lang].format(q if q[-1] in "?.:!" else q + ".", gold if yes else R.choice([x for x in o if x != gold])), gold=yes, choices=None, abstain=False)
    elif R.random() < .1: r = dict(q=q, gold=None, choices=[x for x in o if x != gold], abstain=True)
    else: r = dict(q=q, gold=gold, choices=o, abstain=ab)
    rows.append(dict(task=task, lang=lang, ctx=ctx, tr=tr, held_out=False, **r)); count[task, "es" if tr else lang] += 1

for i, r in enumerate(load_dataset("allenai/qasc", split="train").shuffle(seed=11)):
    # QASC mixes capitalised and plain options at random
    low = lambda c: c[0].lower() + c[1:] if c[1:2].islower() else c
    t = [low(c) for c in r["choices"]["text"]]; f = [x.strip().rstrip(".") + "." for x in (r["fact1"], r["fact2"])]; R.shuffle(f)
    # one row in four carries the two facts to combine; the rest must be answered from memory
    add("science", "en", i % 2 == 1, r["question"], t, t[r["choices"]["label"].index(r["answerKey"])], " ".join(x[0].upper() + x[1:] for x in f) if R.random() < .25 else "")
GENERAL = {"Anatomy", "Physiology", "Biochemistry", "Microbiology", "Pathology", "Pharmacology", "Social & Preventive Medicine"}
for name, cfg, cols in (("rajpurkar/squad_v2", "squad_v2", ("context",)), ("google/boolq", None, ("passage",))):
    for r in load_dataset(name, cfg, split="train").select(range(0, 9000, 3)): WORDS.update(re.findall(r"[a-z]{2,}", " ".join(r[c] for c in cols).lower()))
med = load_dataset("openlifescienceai/medmcqa", split="train").shuffle(seed=11); n = lost = 0
for r in med:
    o = [r[k] for k in ("opa", "opb", "opc", "opd")]
    if r["choice_type"] != "single" or r["subject_name"] not in GENERAL or not all(o) or not 25 < len(r["question"]) < 220 or max(map(len, o)) > 80: continue
    if broken(r["question"] + " " + " ".join(o)): lost += 1; continue
    q = re.sub(r"[\s:-]*\(?\b(January|February|March|April|May|June|July|August|September|October|November|December) (19|20)\d\d\)?", "", r["question"])
    before = len(rows); add("medicine", "en", n >= a.med[0], q, o, o[r["cop"]], keep=(3, 4)); n += len(rows) - before
    if n >= sum(a.med): break
for r in load_dataset("parquet", data_files="hf://datasets/dvilares/head_qa@refs%2Fconvert%2Fparquet/es/train/0000.parquet", split="train").cast_column("image", Image(decode=False)):
    o = {x["aid"]: x["atext"] for x in r["answers"]}
    if r["image"] or r["ra"] not in o or len(r["qtext"]) > 600 or max(map(len, o.values())) > 200: continue
    add("health_exam", "es", False, r["qtext"], list(o.values()), o[r["ra"]], keep=(3, 5))
os.makedirs(a.out, exist_ok=True)
with open(f"{a.out}/spec.jsonl", "w") as h: h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
for (t, l), n in sorted(count.items()): print(f"{t:14}{l} {n}")
print("dropped for broken words", lost); print("total", len(rows), "to translate", sum(r["tr"] for r in rows))
