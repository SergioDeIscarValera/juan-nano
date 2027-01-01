"""Ask juan-nano a question from the terminal. Needs Python, llama-server (llama.cpp) and the GGUF file, nothing else.
  ask.py --gguf juan-nano.Q8_0.gguf --server llama-server                      asks for the text, the question and the options
  ask.py ... --text "I was charged twice." --question "Does the customer want a refund?" [--options "billing;shipping;other"] [--unknown]"""
import argparse, http.client, json, os, re, subprocess, time

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--gguf", default="out/juan-nano-v3.Q8_0.gguf"); p.add_argument("--server", default=".cache/llama/bin/llama-b13876/llama-server")
p.add_argument("--threads", type=int, default=8); p.add_argument("--gpu", action="store_true"); p.add_argument("--port", type=int, default=8096); p.add_argument("--text", default=""); p.add_argument("--question"); p.add_argument("--options", default="", help="separated by ;  leave empty for yes or no"); p.add_argument("--unknown", action="store_true", help="let it answer ? when the text does not say"); p.add_argument("--lang", choices=["es", "en"]); a = p.parse_args()
SYS = {"es": "Eres un motor de decisiones. Responde exactamente un único token de las opciones permitidas.", "en": "You are a decision engine. Reply with exactly one token from the allowed options."}
def layout(lang, text, question, options, unknown):  # the same layout as in training: see common.py
    es = lang == "es"; s = f"{'Contexto' if es else 'Context'}: {text}\n\n" if text else ""; s += f"{'Pregunta' if es else 'Question'}: {question}\n"
    if not options:
        s += "Opciones: SI, NO" if es else "Options: YES, NO"
        if unknown: s += ", ? (usa ? si falta información, es ambiguo o no aplica)" if es else ", ? (use ? if information is missing, ambiguous, or none applies)"
        return s, (["SI"] if es else ["YES"]) + ["NO"] + ["?"] * unknown
    s += ("Opciones:\n" if es else "Options:\n") + "\n".join(f"{'ABCDEFGHIJ'[i]}) {c}" for i, c in enumerate(options))
    if unknown: s += "\n?) Ninguna de las anteriores o falta información" if es else "\n?) None of the above or insufficient information"
    return s, list("ABCDEFGHIJ"[:len(options)]) + ["?"] * unknown
def decide(text, question, options=(), unknown=False, lang=None):
    """Returns the chosen label, the share of each label and the milliseconds."""
    lang = lang or ("es" if re.search(r"[¿¡ñáéíóú]|\b(el|la|los|las|que|de|es|un|una)\b", question.lower()) else "en"); user, labels = layout(lang, text, question, list(options), unknown)
    prompt = f"<|im_start|>system\n{SYS[lang]}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"; c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=120); t = time.perf_counter()
    c.request("POST", "/completion", json.dumps(dict(prompt=prompt, n_predict=1, temperature=1, samplers=["top_k"], top_k=64, n_probs=64, post_sampling_probs=True)), {"Content-Type": "application/json"})
    top = {x["token"]: x["prob"] for x in json.loads(c.getresponse().read())["completion_probabilities"][0]["top_probs"]}; ms = (time.perf_counter() - t) * 1000
    share = {l: top.get(l, 0.) for l in labels}; n = sum(share.values()) or 1; share = {l: v / n for l, v in share.items()}; return max(share, key=share.get), share, ms
if __name__ == "__main__":
    srv = subprocess.Popen([a.server, "-m", a.gguf, "-np", "1", "-c", "2048", "--cache-ram", "0", "-fa", "on", "--host", "127.0.0.1", "--port", str(a.port), *(["-ngl", "99"] if a.gpu else ["--device", "none", "-t", str(a.threads), "-b", "256", "-ub", "256", "-ctk", "q8_0", "-ctv", "q8_0"])],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ | ({"LD_LIBRARY_PATH": os.path.dirname(os.path.abspath(a.server))} if os.name != "nt" else {}))
    def show(text, question, options, unknown):
        best, share, ms = decide(text, question, options, unknown, a.lang); name = {x: o for x, o in zip("ABCDEFGHIJ", options)}
        print(f"\n  >>> {best}{' = ' + name[best] if best in name else ''}   ({ms:.0f} ms)"); [print(f"      {l:3} {v:6.1%} {'#' * round(v * 30)} {name.get(l, '')}") for l, v in sorted(share.items(), key=lambda x: -x[1])]
    try:
        for _ in range(240):
            try: c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=2); c.request("GET", "/health"); assert c.getresponse().status == 200; break
            except Exception: assert srv.poll() is None, "llama-server did not start"; time.sleep(.25)
        if a.question: show(a.text, a.question, [x.strip() for x in a.options.split(";") if x.strip()], a.unknown)
        else:
            print("Juan Chiquito. Texto y opciones pueden ir vacíos; pregunta vacía para salir. / Text and options may be empty; empty question to leave.")
            while True:
                try: q_text = input("\nTexto / Text: ").strip(); q = input("Pregunta / Question: ").strip()
                except (EOFError, KeyboardInterrupt): break
                if not q: break
                o = [x.strip() for x in input("Opciones separadas por ; (vacío = sí o no) / Options: ").split(";") if x.strip()][:10]; show(q_text, q, o, a.unknown)
    finally: srv.terminate()
