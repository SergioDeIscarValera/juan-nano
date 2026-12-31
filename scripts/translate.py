"""v2, step 2: translate the rows marked `tr` to Spanish with opus-mt (CC BY 4.0). Our own question templates use hand-written Spanish."""
import argparse, json, re, time, zlib
import torch
from transformers import AutoTokenizer, MarianMTModel
from common import device_dtype

MT, REV = "Helsinki-NLP/opus-mt-tc-big-en-es", None
TEMPLATES = {
    "Does it necessarily follow from the text that: {}": "¿Se deduce necesariamente del texto lo siguiente? {}",
    "According to the text, is this true? {}": "Según el texto, ¿es esto cierto? {}",
    "Can we conclude the following from the text? {}": "¿Podemos concluir esto a partir del texto? {}",
    "Does the text support this statement? {}": "¿Respalda el texto esta afirmación? {}",
    "Do these facts and rules imply that: {}": "¿Implican estos hechos y reglas lo siguiente? {}",
    "Applying the rules, is this true? {}": "Aplicando las reglas, ¿es esto cierto? {}",
    "Does the text contain the answer to: {}": "¿Contiene el texto la respuesta a esta pregunta? {}",
    "Can this be answered using only the text? {}": "¿Se puede responder a esto solo con el texto? {}",
    "Is the proposed answer correct? {}": "¿Es correcta la respuesta propuesta? {}",
    'Is the user\'s intent "{}"?': "¿La intención del usuario es «{}»?", 'Does this message match "{}"?': "¿Este mensaje corresponde a «{}»?",
    'Is the text about "{}"?': "¿El texto trata sobre «{}»?", 'Does it belong to the category "{}"?': "¿Pertenece a la categoría «{}»?",
    'Should the "{}" team handle this message?': "¿Debe atender este mensaje el equipo de «{}»?",
    "What is the user's intent?": "¿Qué intención tiene el usuario?", "What does the person want to do?": "¿Qué quiere hacer la persona?",
    "Which action matches this message?": "¿A qué acción corresponde este mensaje?", "Classify the request.": "Clasifica la petición.",
    "What does the customer need?": "¿Qué necesita el cliente?", "Which procedure should be started?": "¿Qué trámite hay que iniciar?",
    "Which team should handle this message?": "¿Qué equipo debe atender este mensaje?", "Which department does this belong to?": "¿A qué departamento corresponde?",
    "What is the text about?": "¿De qué trata el texto?", "Which category does it belong to?": "¿A qué categoría pertenece?",
    "Pick the best matching topic.": "Elige el tema que mejor encaja.", "Which section should this be filed under?": "¿En qué sección lo archivarías?"}
GLOSSARY = {"order": "pedido", "datetime": "fecha y hora", "refund": "reembolsos", "play": "reproducir", "track order": "seguimiento del pedido", "iot": "domótica"}
RX = [(re.compile("^" + re.escape(k).replace(r"\{\}", "(.+)") + "$", re.S), v) for k, v in TEMPLATES.items()]
sentences = lambda s: [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[0-9])|\n+", s.strip()) if x.strip()]

def customer_order(s):
    s = re.sub(r"\b(una|la|esta|de la|a la) orden\b", lambda m: {"una": "un", "la": "el", "esta": "este", "de la": "del", "a la": "al"}[m[1]] + " pedido", s)
    return re.sub(r"\borden\b(?= \d)|(?<=\bmi )orden\b|(?<=cambiar )orden\b|(?<=cancelar )orden\b", "pedido", s)

def question(q):
    """Return (Spanish template, English text left to translate or None)."""
    for rx, es in RX:
        m = rx.match(q)
        if m: return es, (m[1] if m.groups() else None)
    return "{}", q

def spanish_labels(r):
    """Spanish messages from MASSIVE carry English label names: translate them in four rows out of five."""
    return not r["tr"] and r["lang"] == "es" and r["task"] in ("intent", "scenario") and zlib.crc32(r["ctx"].encode()) % 5 > 0

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--dir", default="data-v2"); p.add_argument("--batch-tokens", type=int, default=6000); p.add_argument("--limit", type=int); a = p.parse_args()
    dev, dt = device_dtype(); rows = [json.loads(l) for l in open(f"{a.dir}/spec.jsonl")]
    if a.limit: x = [r for r in rows if r["tr"] or spanish_labels(r)]; rows = x[:: len(x) // a.limit]
    need = set()
    for r in rows:
        if r["tr"]:
            _, q = question(r["q"]); need.update(sentences(r["ctx"])); need.update(sentences(q) if q else ()); need.update(r["choices"] or ())
        elif spanish_labels(r): need.update(r["choices"] or re.findall("«(.+?)»", r["q"]))
    need = sorted(need, key=len, reverse=True); print(len(need), "distinct sentences", flush=True)
    tok = AutoTokenizer.from_pretrained(MT, revision=REV); model = MarianMTModel.from_pretrained(MT, revision=REV, dtype=dt).to(dev).eval()
    memo, i, t0, lastlog = {}, 0, time.time(), 0
    with torch.inference_mode():
        while i < len(need):
            n = max(1, min(256, a.batch_tokens // (len(need[i]) // 3 + 8))); b = need[i:i + n]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=400).to(dev)
            out = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=min(480, int(enc.input_ids.shape[1] * 1.6) + 12))
            memo.update(zip(b, tok.batch_decode(out, skip_special_tokens=True))); i += n
            if i - lastlog > 5000: lastlog = i; print(f"translated {i}/{len(need)} {time.time()-t0:.0f}s", flush=True)
    es = lambda s: " ".join(memo[x] for x in sentences(s))
    def label(c):  # short options keep the lower case of the original
        if c in GLOSSARY: return GLOSSARY[c]
        t = memo[c].strip(); t = t.rstrip(".") if not c.endswith(".") else t
        return t[0].lower() + t[1:] if t and c[0].islower() else t
    kept = bad = 0
    with open(f"{a.dir}/spec.es.jsonl", "w") as h:
        for r in rows:
            if r["tr"]:
                r["src"] = r["ctx"] + "|" + r["q"]
                tpl, q = question(r["q"]); src = r["ctx"] + (q or "")
                quoted = "«" in tpl
                j = None; r["q"] = tpl.format(label(q) if quoted and q in memo else es(q)) if q else tpl
                r["ctx"] = es(r["ctx"])
                if r["choices"]:
                    j = r["choices"].index(r["gold"]) if r["gold"] is not None else None
                    r["choices"] = [label(c) for c in r["choices"]]; r["gold"] = r["choices"][j] if j is not None else None
                if r["task"].startswith("support"):  # a customer order is a "pedido", not an "orden"
                    fix = customer_order
                    r["ctx"], r["q"] = fix(r["ctx"]), fix(r["q"])
                    if r["choices"]:
                        r["choices"] = [fix(c) for c in r["choices"]]; r["gold"] = r["choices"][j] if j is not None else None
                ratio = len(r["ctx"] + r["q"]) / max(1, len(src))
                # drop broken translations: empty, runaway or repeated text, or options that became equal
                if not r["q"].strip() or ratio > 4 and len(src) > 60 or ratio < .5 or re.search(r"(\b\w+\b)(\W+\1){4,}", r["ctx"] + r["q"]) or (r["choices"] and (len({c.lower() for c in r["choices"]}) < len(r["choices"]) or not all(r["choices"]))):
                    bad += 1; continue
                r["lang"] = "es"
            elif spanish_labels(r):
                if r["choices"]:
                    j = r["choices"].index(r["gold"]) if r["gold"] is not None else None; c = [label(x) for x in r["choices"]]
                    if len(set(c)) == len(c): r["choices"], r["gold"] = c, c[j] if j is not None else None
                else: r["q"] = re.sub("«(.+?)»", lambda m: f"«{label(m[1])}»", r["q"])
            kept += 1; h.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"TRANSLATED kept {kept} dropped {bad} in {time.time()-t0:.0f}s")
