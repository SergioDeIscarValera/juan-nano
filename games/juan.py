"""What both games share: the questions to juan-nano and the page where you watch it play. Needs Python and llama-server (llama.cpp), nothing else."""
import argparse, http.client, json, mimetypes, os, shutil, signal, socket, subprocess, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
SYSTEM = "You are a decision engine. Reply with exactly one token from the allowed options."


def arguments(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gguf", default="juan-nano.Q8_0.gguf", help="the model file"); p.add_argument("--server", default="llama-server", help="the llama-server program of llama.cpp")
    p.add_argument("--gpu", action="store_true", help="use the graphics card"); p.add_argument("--threads", type=int, default=6, help="processor threads for the model")
    p.add_argument("--port", type=int, default=8100, help="port of the page"); p.add_argument("--no-browser", action="store_true", help="do not open the page")
    return p


def free_port(wanted=0):
    for port in (wanted, 0):
        with socket.socket() as s:
            if os.name != "nt": s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try: s.bind(("127.0.0.1", port)); return s.getsockname()[1]
            except OSError: pass


class Juan:
    """Starts llama-server and asks it one-token decisions."""

    def __init__(self, a):
        server = shutil.which(a.server); gguf = os.path.abspath(a.gguf)
        if not server: raise SystemExit(f"llama-server not found: {a.server}. Get llama.cpp, and give its path with --server.")
        if not os.path.exists(gguf): raise SystemExit(f"Model not found: {a.gguf}. Download it from https://huggingface.co/PolloScript/juan-nano, and give its path with --gguf.")
        server = os.path.abspath(server); self.port = free_port(); self.lock = threading.Lock(); self.where = "on the graphics card" if a.gpu else f"on the processor, {a.threads} threads"
        env = os.environ | ({"LD_LIBRARY_PATH": os.pathsep.join(filter(None, [os.path.dirname(server), os.environ.get("LD_LIBRARY_PATH")]))} if os.name != "nt" else {})
        self.process = subprocess.Popen([server, "-m", gguf, "-np", "1", "-c", "2048", "--cache-ram", "0", "-t", str(a.threads), "--host", "127.0.0.1", "--port", str(self.port), *(["-ngl", "99"] if a.gpu else ["--device", "none"])], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):
            if self.process.poll() is not None: raise SystemExit("llama-server stopped. Run it by hand with the same model to see why.")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2); c.request("GET", "/health")
                if c.getresponse().status == 200: break
            except OSError: pass
            time.sleep(.25)
        else: self.close(); raise SystemExit("llama-server did not get ready in a minute.")
        self.connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)

    def ask(self, question, options=None, text=""):
        """Returns the answer, its share among the allowed answers and the milliseconds it took. Without options it is yes or no."""
        labels = list("ABCDEFGHIJ"[:len(options)]) if options else ["YES", "NO"]
        listed = "Options:\n" + "\n".join(f"{l}) {o}" for l, o in zip(labels, options)) if options else "Options: YES, NO"
        context = f"Context: {text}\n\n" if text else ""   # the layout of the training
        prompt = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{context}Question: {question}\n{listed}<|im_end|>\n<|im_start|>assistant\n"
        body = json.dumps(dict(prompt=prompt, n_predict=1, temperature=1, samplers=["top_k"], top_k=64, n_probs=64, post_sampling_probs=True, cache_prompt=True))
        with self.lock:
            t = time.perf_counter(); r = self.post(body); ms = (time.perf_counter() - t) * 1000
        top = {x["token"]: x["prob"] for x in r["completion_probabilities"][0]["top_probs"]}; best = max(labels, key=lambda l: top.get(l, 0.))
        return options[labels.index(best)] if options else best, top.get(best, 0.) / (sum(top.get(l, 0.) for l in labels) or 1), ms

    def post(self, body):
        for again in (True, False):
            try: self.connection.request("POST", "/completion", body, {"Content-Type": "application/json"}); return json.loads(self.connection.getresponse().read())
            except (OSError, http.client.HTTPException):   # llama-server hangs up after a few quiet seconds
                self.connection.close()
                if not again: raise

    def close(self): self.process.terminate(); self.process.wait()


def watch(a, page, routes):
    """Serves the page on this computer only, opens it and waits for Ctrl+C. A route gets the query and the body, and returns (type, bytes, extra headers)."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"; disable_nagle_algorithm = True   # without this each answer waits 40 ms more
        def log_message(self, *_): pass
        def reply(self, code, kind, body, extra=()):
            try:
                self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); [self.send_header(*h) for h in extra]
                self.end_headers(); self.wfile.write(body)
            except ConnectionError: self.close_connection = True   # the page was closed
        def do_GET(self):
            u = urlparse(self.path); body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if u.path in routes:
                try: kind, out, extra = routes[u.path](parse_qs(u.query), body)
                except (OSError, http.client.HTTPException): return self.reply(503, "text/plain", b"The model is not running")
                return self.reply(200, kind, out, extra)
            f = os.path.realpath(os.path.join(WEB, page if u.path == "/" else unquote(u.path).lstrip("/")))
            if not f.startswith(os.path.realpath(WEB) + os.sep) or not os.path.isfile(f): return self.reply(404, "text/plain", b"Not found")
            kind = {".js": "text/javascript", ".svg": "image/svg+xml", ".ttf": "font/ttf"}.get(os.path.splitext(f)[1]) or mimetypes.guess_type(f)[0] or "application/octet-stream"
            with open(f, "rb") as h: self.reply(200, kind, h.read())
        do_POST = do_GET
    srv = ThreadingHTTPServer(("127.0.0.1", free_port(a.port)), Handler); srv.daemon_threads = True; url = f"http://127.0.0.1:{srv.server_port}/"
    print(f"Watch it at {url}   Ctrl+C to leave", flush=True)
    if not a.no_browser: webbrowser.open(url)
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # closed from outside: leave as with Ctrl+C, and take llama-server along
    try: srv.serve_forever()
    except KeyboardInterrupt: print()
    finally: srv.server_close()
