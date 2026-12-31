"""Near-duplicate audit: how much of each test set has an almost identical text in train.
Similarity is the Jaccard index of character 4-grams over the part that identifies the row (text, or question when there is no text)."""
import argparse, collections, json, re, unicodedata
import numpy as np
from common import EVAL

p = argparse.ArgumentParser(); p.add_argument("--dir", default="data-v2"); p.add_argument("--sim", type=float, default=.7); p.add_argument("--write-clean", action="store_true"); a = p.parse_args()
norm = lambda s: re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).lower()).strip()
def body(u):
    m = re.match(r"(?:Contexto|Context): (.*?)\n\n(?:Pregunta|Question): (.*?)\n(?:Opciones|Options)", u, re.S)
    return norm(m[1]) if m else norm(re.match(r"(?:Pregunta|Question): (.*?)\n(?:Opciones|Options)", u, re.S)[1])
grams = lambda s: {hash(s[i:i + 4]) for i in range(max(1, len(s) - 3))}
train = sorted({body(json.loads(l)["messages"][1]["content"]) for l in open(f"{a.dir}/train.jsonl")})
index, size = collections.defaultdict(list), np.zeros(len(train))
for i, t in enumerate(train):
    g = grams(t); size[i] = len(g)
    for x in g: index[x].append(i)
index = {k: np.array(v, dtype=np.int32) for k, v in index.items()}
def nearest(s):
    g = grams(s); lists = sorted((index[x] for x in g if x in index), key=len)
    if not lists: return 0., ""
    # a match above the threshold must share many grams, so the most common ones can be skipped when finding candidates
    keep = lists[: max(1, int(len(g) * (1 - a.sim)) + 1)]; cand = np.unique(np.concatenate(keep))
    cand = cand[(size[cand] >= a.sim * len(g)) & (size[cand] <= len(g) / a.sim)]
    if len(cand) == 0: return 0., ""
    hit = np.zeros(len(train), dtype=np.int32)
    for l in lists: hit[l] += 1
    j = hit[cand] / (len(g) + size[cand] - hit[cand]); b = int(j.argmax()); return float(j[b]), train[cand[b]]
sets = {"811": [(r["task"], r["prompt"], None) for r in json.load(open(EVAL))]}
for f in ("val", "ood"): sets[f] = [(json.loads(l)["task"], json.loads(l)["messages"][1]["content"], l) for l in open(f"{a.dir}/{f}.jsonl")]
for name, rows in sets.items():
    n, bad, ex, clean = collections.Counter(), collections.Counter(), {}, []
    for t, u, l in rows:
        s, w = nearest(body(u)); n[t] += 1
        if s >= a.sim: bad[t] += 1; ex.setdefault(t, (round(s, 2), body(u)[:90], w[:90]))
        else: clean.append(l)
    print(f"== {name}: {sum(bad.values())} of {len(rows)} rows have a near copy in train"); [print(f"   {t}: {bad[t]}/{n[t]}  {ex[t]}") for t in sorted(bad, key=lambda t: -bad[t] / n[t])]
    if a.write_clean and name != "811": open(f"{a.dir}/{name}.strict.jsonl", "w").writelines(clean)
