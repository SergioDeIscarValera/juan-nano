"""v3, step 4: add labelled rows to a labelled data set, without any row that resembles a test question in either language."""
import argparse, collections, json, os, random, re, unicodedata
import numpy as np
from common import EVAL, valid_tokens

p = argparse.ArgumentParser(); p.add_argument("--base", default="data-v2"); p.add_argument("--add", default="data-know"); p.add_argument("--out", default="data-v3"); p.add_argument("--tests", default="data-v2", help="data set that holds the test rows"); p.add_argument("--sim", type=float, default=.6)
p.add_argument("--agree", type=float, default=0, help="for generated rows: keep those where the teacher gives the same answer with at least this probability"); a = p.parse_args()
norm = lambda s: re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).lower()).strip()
grams = lambda s: {s[i:i + 4] for i in range(max(1, len(s) - 3))}
def question(u): return norm(re.search(r"(?:Pregunta|Question): (.*?)\n(?:Opciones|Options)", u, re.S)[1])
load = lambda f: [json.loads(l) for l in open(f)]
tests = {question(r["prompt"]) for r in json.load(open(EVAL))}
for f in ("val.strict", "ood.strict"): tests |= {question(r["messages"][1]["content"]) for r in load(f"{a.tests}/{f}.jsonl")}
tests |= {norm(r["q"]) for r in load(f"{a.tests}/spec.jsonl") if r["held_out"]}  # English originals of the translated test rows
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
def agrees(r):
    if not a.agree: return True
    z = np.array(r["teacher"]); z = np.exp(z - z.max()); return z[valid_tokens(r["user"]).index(r["answer"])] / z.sum() >= a.agree
added = {f: load(f"{a.add}/{f}.teacher.jsonl") for f in ("train", "val")}; kept = {f: [r for r in x if agrees(r)] for f, x in added.items()}
if a.agree:
    n, k = (collections.Counter(r["task"] for r in x["train"]) for x in (added, kept)); print("teacher agrees:", {t: f"{k[t]}/{n[t]}" for t in sorted(n)})
new, near, twice = [], [], 0
train = load(f"{a.base}/train.teacher.jsonl"); known = {question(r["user"]) for r in train if not r["user"].startswith(("Contexto:", "Context:"))}
for r in kept["train"]:
    if not r["user"].startswith(("Contexto:", "Context:")) and question(r["user"]) in known: twice += 1; continue
    q = question(r["user"]); s, w = max(nearest(strip(x)) for x in {q} | src[q]); (near if s >= a.sim else new).append((round(float(s), 2), strip(q)[:90], w[:90], r))
print(f"already in the base: {twice}"); print(f"dropped {len(near)} of {len(near)+len(new)} new rows for resembling a test question"); [print("  ", *x[:3], sep=" | ") for x in near[:8]]
train += [x[3] for x in new]; random.Random(3).shuffle(train); val = load(f"{a.base}/val.teacher.jsonl") + kept["val"]
os.makedirs(a.out, exist_ok=True)
for f, d in (("train", train), ("val", val)):
    with open(f"{a.out}/{f}.teacher.jsonl", "w") as h: h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in d)
print("EXTENDED", len(train), "train", len(val), "val")
