"""v2, step 3: render prompts, drop anything that touches the 811, and split without shared texts.
Held-out families go to ood.jsonl: never trained on, they measure generalisation."""
import argparse, collections, json, random, re, unicodedata
from common import EVAL, SYS, user_prompt

p = argparse.ArgumentParser(); p.add_argument("--dir", default="data-v2"); p.add_argument("--val", type=int, default=2500); a = p.parse_args(); R = random.Random(5)
norm = lambda s: re.sub(r"\W+", " ", unicodedata.normalize("NFKC", s).lower()).strip()
bench = set()
for r in json.load(open(EVAL)): bench |= {norm(r["context"]), norm(r["question"]), norm(r["question"].split("que: ")[-1])}
original = [json.loads(l) for l in open(f"{a.dir}/spec.jsonl")]
# generic questions and templates are shared by many rows; they do not identify a text
generic = {q for q, n in collections.Counter(norm(r["q"]) for r in original).items() if n > 5}
benchq = {norm(r["question"]) for r in json.load(open(EVAL)) if r["task"] in ("boolq_bin", "strategyqa_bin")}
bench = {b for b in bench if len(b) > 12} - {b for b in bench if b in generic}
def keys(r):
    k = {norm(r["ctx"])} if r["ctx"] else set()
    m = re.match(r"1\) (.*) 2\) (.*)$", r["ctx"], re.S)
    if m: k |= {norm(m[1]), norm(m[2])}
    q = norm(r["q"]); k |= {q} if q not in generic and r["choices"] is None or not r["ctx"] else set()
    return {x for x in k if len(x) > 3}
# translated rows are compared with the benchmark through their English original as well
rows, seen, drop = [], set(), collections.Counter()
banned_en = {norm(o["ctx"] + "|" + o["q"]) for o in original if (norm(o["ctx"]) in bench or norm(o["q"]) in bench or norm(o["q"]) in benchq)}
for l in open(f"{a.dir}/spec.es.jsonl"):
    r = json.loads(l); k = keys(r)
    if k & bench or norm(r["ctx"] + "|" + r["q"]) in banned_en or (r.get("src") and norm(r["src"]) in banned_en): drop["benchmark"] += 1; continue
    yes = "SI" if r["lang"] == "es" else "YES"
    ans = ("?" if r["gold"] is None else yes if r["gold"] else "NO") if r["choices"] is None else "?" if r["gold"] is None else "ABCDEFGHIJ"[r["choices"].index(r["gold"])]
    u = user_prompt(r["lang"], r["ctx"], r["q"], r["choices"], r["abstain"])
    if u in seen: drop["duplicate"] += 1; continue
    seen.add(u); rows.append((r, k, {"task": f"{r['task']}_{r['lang']}", "messages": [{"role": "system", "content": SYS[r["lang"]]}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}]}))
R.shuffle(rows); ood = [x for x in rows if x[0]["held_out"]]; rest = [x for x in rows if not x[0]["held_out"]]
val = rest[:min(a.val, len(rest) // 10)]; held = set().union(*(k for _, k, _ in val), *(k for _, k, _ in ood)); train = [x for x in rest[len(val):] if not held & x[1]]
drop["shares text with val or ood"] = len(rest) - len(val) - len(train)
for f, part in (("train", train), ("val", val), ("ood", ood)):
    with open(f"{a.dir}/{f}.jsonl", "w") as h: h.writelines(json.dumps(m, ensure_ascii=False) + "\n" for _, _, m in part)
    c = collections.Counter(m["task"] for _, _, m in part); print(f, len(part), f"es {sum(v for t, v in c.items() if t.endswith('_es'))/max(1,len(part)):.0%}", dict(sorted(c.items())))
    print("   answers", dict(collections.Counter(m["messages"][2]["content"] for _, _, m in part)))
print("dropped", dict(drop))
