"""v3, step 4: add labelled rows to a labelled data set, without any row that resembles a test question in either language."""
import argparse, collections, json, os, random, re, unicodedata
import numpy as np
from common import EVAL

p = argparse.ArgumentParser(); p.add_argument("--base", default="data-v2"); p.add_argument("--add", default="data-know"); p.add_argument("--out", default="data-v3"); p.add_argument("--sim", type=float, default=.6); a = p.parse_args()
norm = lambda s: re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).lower()).strip()
grams = lambda s: {s[i:i + 4] for i in range(max(1, len(s) - 3))}
def question(u): return norm(re.search(r"(?:Pregunta|Question): (.*?)\n(?:Opciones|Options)", u, re.S)[1])
load = lambda f: [json.loads(l) for l in open(f)]
tests = {question(r["prompt"]) for r in json.load(open(EVAL))}
for f in ("val.strict", "ood.strict"): tests |= {question(r["messages"][1]["content"]) for r in load(f"{a.base}/{f}.jsonl")}
tests |= {norm(r["q"]) for r in load(f"{a.base}/spec.jsonl") if r["held_out"]}  # English originals of the translated test rows
tests = sorted(t for t in tests if len(t) > 11); G = [grams(t) for t in tests]; size = np.array([len(g) for g in G]); index = collections.defaultdict(list)
for i, g in enumerate(G):
    for x in g: index[x].append(i)
index = {k: np.array(v) for k, v in index.items()}
def nearest(q):
    g = grams(q); hit = np.zeros(len(tests), dtype=np.int32)
    for x in g:
        if x in index: hit[index[x]] += 1
    j = hit / (len(g) + size - hit); b = int(j.argmax()); return j[b], tests[b]
strip = lambda q: re.sub(r"^(is the proposed answer correct|es correcta la respuesta propuesta) | (proposed answer|respuesta propuesta) .*$", "", q)
# the English original travels only in the spec, so both forms of a translated row are checked
src = collections.defaultdict(set)
for r in load(f"{a.add}/spec.es.jsonl"):
    if r.get("src"): src[norm(r["q"])].add(norm(r["src"].split("|", 1)[1]))
new, near = [], []
for r in load(f"{a.add}/train.teacher.jsonl"):
    q = question(r["user"]); s, w = max(nearest(strip(x)) for x in {q} | src[q]); (near if s >= a.sim else new).append((round(float(s), 2), strip(q)[:90], w[:90], r))
print(f"dropped {len(near)} of {len(near)+len(new)} new rows for resembling a test question"); [print("  ", *x[:3], sep=" | ") for x in near[:8]]
train = load(f"{a.base}/train.teacher.jsonl") + [x[3] for x in new]; random.Random(3).shuffle(train); val = load(f"{a.base}/val.teacher.jsonl") + load(f"{a.add}/val.teacher.jsonl")
os.makedirs(a.out, exist_ok=True)
for f, d in (("train", train), ("val", val)):
    with open(f"{a.out}/{f}.teacher.jsonl", "w") as h: h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in d)
print("EXTENDED", len(train), "train", len(val), "val")
