"""Decisions per second, latency and accuracy of a GGUF file with llama-server, at several numbers of simultaneous requests.
Needs only Python. The questions come already tokenised: `bench.py --export FILE` writes them (that step needs the tokenizer)."""
import argparse, http.client, json, os, queue, random, statistics, subprocess, threading, time

p = argparse.ArgumentParser(); p.add_argument("--export"); p.add_argument("--data", default="data-v2/ood.strict.jsonl"); p.add_argument("--rows", default="bench.json")
p.add_argument("--gguf"); p.add_argument("--server", default="llama-server"); p.add_argument("--name", default="?"); p.add_argument("--cpu", action="store_true", help="do not use the GPU"); p.add_argument("--threads", type=int, default=4)
p.add_argument("--levels", default="1,8,32,64"); p.add_argument("--seconds", type=float, default=8); p.add_argument("--full", action="store_true", help="also answer every question once, at the last level, and count the right ones")
p.add_argument("--ctx", type=int, default=768, help="tokens per request"); p.add_argument("--probs", type=int, default=64, help="0 asks for the token alone"); p.add_argument("--reuse", action="store_true", help="keep the shared start of the prompts in memory instead of computing it again"); p.add_argument("--ubatch", type=int, default=2048); p.add_argument("--extra", default="--kv-unified", help="more options for llama-server; without one shared cache, prompts of different lengths are computed in small pieces"); p.add_argument("--out", default="bench-out.jsonl"); p.add_argument("--port", type=int, default=8098); a = p.parse_args()
if a.export:
    from transformers import AutoTokenizer
    from common import *
    ex = encode(load_rows(a.data), AutoTokenizer.from_pretrained(STUDENT, revision=STUDENT_REV), 4096)
    json.dump([[e["ids"], e["valid"], e["gold"]] for e in ex], open(a.export, "w")); print(len(ex), "rows, longest", max(len(e["ids"]) for e in ex)); raise SystemExit
rows = json.load(open(a.rows)); levels = [int(x) for x in a.levels.split(",")]; np_ = max(levels)
args = [a.server, "-m", a.gguf, "-np", str(np_), "-c", str(np_ * a.ctx), "--cache-ram", "0", "-fa", "on", "--host", "127.0.0.1", "--port", str(a.port)]
args += ["--device", "none", "-t", str(a.threads), "-tb", str(a.threads), "-b", "512", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0"] if a.cpu else ["-ngl", "99", "-b", str(a.ubatch), "-ub", str(a.ubatch)]
args += a.extra.split()
log = open("bench-server.log", "w"); srv = subprocess.Popen(args, stdout=log, stderr=log, env=os.environ | ({"LD_LIBRARY_PATH": os.path.dirname(a.server)} if os.name != "nt" else {}))
def ask(c, r):
    # probabilities after a top-k cut: ranking the whole vocabulary of 151,000 tokens for every answer would cost more than the model itself
    body = json.dumps(dict(prompt=r[0], n_predict=1, temperature=1, samplers=["top_k"], top_k=a.probs, n_probs=a.probs, post_sampling_probs=True, cache_prompt=a.reuse)) if a.probs else json.dumps(dict(prompt=r[0], n_predict=1, temperature=0, cache_prompt=a.reuse, return_tokens=True))
    c.request("POST", "/completion", body, {"Content-Type": "application/json"}); x = json.loads(c.getresponse().read())
    if not a.probs: return x["tokens"][:1] == [r[1][r[2]]]
    lp = {y["id"]: y["prob"] for y in x["completion_probabilities"][0]["top_probs"]}; s = [lp.get(v, -1) for v in r[1]]; return max(s) >= 0 and max(range(len(s)), key=s.__getitem__) == r[2]
def run(n, todo, limit):
    """n clients, each sends its next question when the previous answer arrives"""
    q = queue.SimpleQueue(); [q.put(r) for r in todo]; res, err = [], []; end = time.perf_counter() + limit
    def client():
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=120)
        while time.perf_counter() < end:
            try: r = q.get_nowait()
            except queue.Empty: return
            t = time.perf_counter()
            try: ok = ask(c, r)
            except Exception as e: err.append(repr(e)); return
            res.append((t, time.perf_counter(), ok, len(r[0])))
    T = [threading.Thread(target=client) for _ in range(n)]; [t.start() for t in T]; [t.join() for t in T]
    assert not err and res, err[:2]
    w = max(r[1] for r in res) - min(r[0] for r in res); ms = sorted((r[1] - r[0]) * 1000 for r in res)
    return dict(clients=n, answers=len(res), per_s=round(len(res) / w, 1), tokens_per_s=round(sum(r[3] for r in res) / w), p50_ms=round(statistics.median(ms), 1), p95_ms=round(ms[int(.95 * (len(ms) - 1))], 1), right=sum(r[2] for r in res))
try:
    for _ in range(120):
        try: c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=2); c.request("GET", "/health"); assert c.getresponse().status == 200; break
        except Exception: assert srv.poll() is None, "llama-server stopped, see bench-server.log"; time.sleep(.5)
    R = random.Random(0); base = dict(name=a.name, file=os.path.basename(a.gguf), cpu=a.cpu, threads=a.threads if a.cpu else None, probs=a.probs, ubatch=None if a.cpu else a.ubatch, extra=a.extra, reuse=a.reuse); run(min(8, np_), R.sample(rows, 64), 20)  # warm-up
    with open(a.out, "a") as f:
        for n in levels:
            r = base | dict(kind="speed") | run(n, [x for _ in range(40) for x in R.sample(rows, len(rows))], a.seconds); print(json.dumps(r), flush=True); f.write(json.dumps(r) + "\n")
        if a.full: r = base | dict(kind="full", rows=len(rows)) | run(np_, rows, 600); print(json.dumps(r), flush=True); f.write(json.dumps(r) + "\n")
finally: srv.terminate()
