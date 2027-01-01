"""Accuracy and speed of a GGUF file with llama.cpp on the CPU, one question at a time, and how often it agrees with the original model."""
import argparse, json, os, random, statistics, subprocess, time, urllib.request
from transformers import AutoTokenizer
from common import *

p = argparse.ArgumentParser(); p.add_argument("gguf"); p.add_argument("--data", default="data-v2/ood.strict.jsonl"); p.add_argument("--limit", type=int, default=200); p.add_argument("--threads", type=int, default=4)
p.add_argument("--preds", help="answers of the original model on the same file, from compare.py"); p.add_argument("--bin", default=".cache/llama/bin/llama-b13876"); p.add_argument("--ctx", type=int, default=4096, help="longest text it can read, in tokens; memory is reserved for it"); p.add_argument("--extra", default="", help="more options for llama-server"); p.add_argument("--port", type=int, default=8097); a = p.parse_args()
tok = AutoTokenizer.from_pretrained(STUDENT, revision=STUDENT_REV); rows = load_rows(a.data); ex = encode(rows, tok, 4096); assert len(ex) == len(rows)
pick = sorted(random.Random(0).sample(range(len(ex)), min(a.limit, len(ex)))); ref = json.load(open(a.preds))["logits"] if a.preds else None
srv = subprocess.Popen([f"{a.bin}/llama-server", "-m", a.gguf, "-t", str(a.threads), "-np", "1", "-c", str(a.ctx), "--cache-ram", "0", *a.extra.split(), "--host", "127.0.0.1", "--port", str(a.port)], env=os.environ | {"LD_LIBRARY_PATH": a.bin}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def post(path, body): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60))
try:
    for _ in range(60):
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2); break
        except Exception: time.sleep(.5)
    ok = same = miss = 0; ms = []; n = []
    for i in pick:
        e = ex[i]; t = time.time(); r = post("/completion", dict(prompt=e["ids"], n_predict=1, temperature=0, n_probs=60, cache_prompt=False)); ms.append((time.time() - t) * 1000); n.append(len(e["ids"]))
        lp = {x["id"]: x["logprob"] for x in r["completion_probabilities"][0]["top_logprobs"]}; s = [lp.get(v, -99) for v in e["valid"]]; b = max(range(len(s)), key=s.__getitem__); miss += max(s) == -99
        ok += b == e["gold"]; same += ref is not None and b == max(range(len(s)), key=ref[i].__getitem__)
    smaps = {l.split()[0]: int(l.split()[1]) / 1e6 for l in open(f"/proc/{srv.pid}/smaps_rollup") if l.startswith(("Pss_Anon", "Pss_File"))}; rss = int(next(l for l in open(f"/proc/{srv.pid}/status") if l.startswith("VmRSS")).split()[1]) / 1e6
finally: srv.terminate()
ms.sort(); k = len(pick); print(f"{os.path.basename(a.gguf)} {os.path.getsize(a.gguf)/1e6:.0f} MB, RAM {rss:.2f} GB (weights file {smaps["Pss_File:"]:.2f}, working memory {smaps["Pss_Anon:"]:.2f}), {a.threads} threads, {a.ctx} tokens of context {a.extra}: {ok}/{k} right ({ok/k:.1%})" + (f", original {sum(max(range(len(ref[i])), key=ref[i].__getitem__) == ex[i]['gold'] for i in pick)}/{k}, same answer {same}/{k}" if ref else "") + f"; median {statistics.median(ms):.0f} ms, p95 {ms[int(.95*k)]:.0f} ms, {statistics.mean(n):.0f} tokens; no valid label {miss}")
