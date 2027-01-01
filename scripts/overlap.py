"""Near copies of the test questions in the final training data, compared by `text` (the context) or by `question` alone.
This gives the overlap published with the results: 7 of the 811 by text and 7 others by question. audit.py does the same for an earlier data set."""
import argparse, collections, json, re, unicodedata
import numpy as np
from common import EVAL

p = argparse.ArgumentParser(); p.add_argument("mode", choices=["text", "question"]); p.add_argument("--train", default="data-v5/train.teacher.jsonl"); p.add_argument("--tests", default="data-v2"); p.add_argument("--sim", type=float, default=.6); p.add_argument("--out", default="out"); a = p.parse_args(); SIM, mode = a.sim, a.mode
norm = lambda s: re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).lower()).strip()
def body(u):
    m = re.match(r"(?:Contexto|Context): (.*?)\n\n(?:Pregunta|Question): (.*?)\n(?:Opciones|Options)", u, re.S)
    if m: return norm(m[1] if mode == "text" else m[2])
    m = re.match(r"(?:Pregunta|Question): (.*?)\n(?:Opciones|Options)", u, re.S); return norm(m[1]) if m else norm(u)
grams = lambda s: {hash(s[i:i+4]) for i in range(max(1, len(s)-3))}
train = collections.Counter(body(json.loads(l)["user"]) for l in open(a.train)); T = [t for t in train if len(t) > 11]
tests = {"811": [(r["task"], body(r["prompt"])) for r in json.load(open(EVAL))]}
for f in ("val", "ood"): tests[f] = [(r["task"], body(r["messages"][1]["content"])) for r in map(json.loads, open(f"{a.tests}/{f}.strict.jsonl"))]
# index the small side (tests), stream the big side (train)
Q = sorted({q for v in tests.values() for _, q in v if len(q) > 11}); G = [grams(q) for q in Q]; size = np.array([len(g) for g in G]); ix = collections.defaultdict(list)
for i, g in enumerate(G):
    for x in g: ix[x].append(i)
ix = {k: np.array(v) for k, v in ix.items()}; best = np.zeros(len(Q)); who = [""] * len(Q)
for t in T:
    g = grams(t); hit = np.zeros(len(Q), dtype=np.int32)
    for x in g:
        if x in ix: hit[ix[x]] += 1
    j = hit / (len(g) + size - hit)
    for b in np.flatnonzero((j > best) & (j > .45)): best[b] = j[b]; who[b] = t
B = dict(zip(Q, zip(best, who)))
for k, v in tests.items():
    bad = [(i, t, q, *B[q]) for i, (t, q) in enumerate(v) if q in B and B[q][0] >= SIM]; c = collections.Counter(t for _, t, *_ in bad)
    print(f"== {mode} {k}: {len(bad)} of {len(v)} with a near copy at {SIM}", dict(c)); [print("  ", round(s, 2), t, "|", q[:80], "|", w[:80]) for _, t, q, s, w in sorted(bad, key=lambda b: -b[3])[:6]]
    if k == "811": json.dump([b[0] for b in bad], open(f"{a.out}/near811.{mode}.json", "w"))
