"""v4, step 1: the teacher's own base model (Qwen3-4B-Instruct, Apache 2.0) writes new knowledge questions in English and Spanish.
Its answers are not trusted: label.py asks the tuned teacher afterwards and extend.py keeps only the rows where both agree.
--spec turns the raw text into the spec format of collect.py."""
import argparse, collections, itertools, json, os, random, re, time

SCIENCE = """states of matter and their changes; heat, temperature and insulation; light, colour and shadows; sound and vibrations; forces, friction and motion; gravity and weight; simple machines and levers; electric circuits and conductors; magnets and electromagnets; energy forms and conversions; renewable and non-renewable energy; density and floating; pressure in liquids and gases; waves and their properties; atoms, elements and compounds; the periodic table; mixtures, solutions and separation; chemical reactions and physical changes; acids, bases and pH; metals, corrosion and materials; combustion and fire; the water cycle; weather, clouds and wind; climate and seasons; the atmosphere and the greenhouse effect; rocks, minerals and the rock cycle; soil, erosion and weathering; volcanoes, earthquakes and plate tectonics; fossils and the history of the Earth; oceans, tides and currents; the Moon, its phases and eclipses; the Solar System and planets; stars, galaxies and the Universe; day, night and the movements of the Earth; cells and their parts; photosynthesis and plant nutrition; plant parts, seeds and pollination; animal groups and their features; food chains and food webs; ecosystems and habitats; adaptation and natural selection; heredity, genes and inherited traits; learned and instinctive behaviour of animals; life cycles and reproduction; the digestive system and nutrition; the heart, blood and circulation; lungs and breathing; bones, muscles and movement; the brain, nerves and senses; the immune system, germs and vaccines; hormones and body regulation; bacteria, viruses and fungi; pollution and waste; recycling and conservation of resources; endangered species and human impact; scientific method, variables and experiments; laboratory tools, units and measurement; laboratory and home safety; reading graphs and drawing conclusions; technology, inventions and engineering design; melting, boiling and freezing points; evaporation and condensation at home; conduction, convection and radiation of heat; mirrors, lenses and reflection; echoes, pitch and loudness; balanced and unbalanced forces; speed, distance and time; inclined planes, pulleys and wheels; batteries, bulbs and switches in series and in parallel; static electricity and lightning; kinetic and potential energy; solar, wind and water power; fossil fuels and how they formed; mass, volume and density; protons, neutrons and electrons; water as a solvent; rust, burning and cooking as chemical changes; conservation of mass; gases in the air; rain, snow, hail and humidity; hurricanes, tornadoes and storms; why there are seasons; deserts, rainforests, tundra and other biomes; how mountains, valleys and deltas form; igneous, sedimentary and metamorphic rocks; fresh water, groundwater and rivers; the Sun as a star and source of energy; comets, asteroids and meteors; space travel and satellites; animal and plant cells compared; roots, stems, leaves and flowers; seed dispersal and germination; mammals, birds, reptiles, amphibians and fish; insects, spiders and other invertebrates; predators, prey and competition; decomposers and the carbon cycle; camouflage, migration and hibernation; extinction and changes in the environment; dominant and recessive traits; metamorphosis of butterflies and frogs; teeth, stomach and intestines; healthy diet and vitamins; exercise, pulse and breathing; eyes, ears, skin, nose and tongue; infectious diseases and how they spread; antibiotics, vaccines and medicines; kidneys, water and waste in the body; water pollution and its effects; air pollution and acid rain; deforestation and soil loss; fair tests and control groups; choosing the right measuring instrument; microscopes, telescopes and thermometers; models and their limits in science; steps of the engineering design process; how inventions changed daily life""".split("; ")
GENERAL = """world geography and capitals; rivers, mountains and climates of the world; ancient civilisations; the Middle Ages and the modern age; the twentieth century; history and geography of Spain and Latin America; famous works of literature; painting, music and cinema; sports and their rules; food, cooking and ingredients; animals in daily life and farming; professions and the tools they use; money, prices and basic economics; laws, rights and government; the internet and computers; transport and vehicles; household objects and what they are for; health, first aid and hygiene; time, dates and calendars; sizes, weights and speeds of common things; religions, festivals and customs; languages and the meaning of words; famous people and what they did; what is physically possible in everyday situations""".split("; ")
LEVEL = ["for children aged 9 to 11", "for pupils aged 12 to 14", "for students aged 15 to 17"]
ANGLE = ["about causes and effects", "about a short everyday situation", "asking what would happen if something changed", "about definitions, described without naming the term", "comparing two things", "asking for the best example", "about what something is used for", "about an observation or an experiment and what it shows", "asking for the most likely explanation", "about facts that people often get wrong"]
LANG = {"en": "English", "es": "Spanish from Spain, natural and correct, with no English words"}
LIST = """Write 6 different multiple-choice questions {level} on this topic: {topic}. Make them {angle}.
Write everything in {lang}. Each question must be understandable on its own and have exactly one clearly correct answer. The wrong answers must be plausible but clearly wrong.
Every answer is short, from 1 to 8 words, and the four have a similar length. Never explain an answer or say whether it is right or wrong.
Use exactly this format, one block per question, with nothing else:
Q: question
RIGHT: correct answer
WRONG: wrong answer
WRONG: wrong answer
WRONG: wrong answer"""
YESNO = """Write 8 different yes-or-no questions {level} on this topic: {topic}. Make them {angle}. They should need a small step of reasoning, not only memory.
Write the questions in {lang}. Each question must be understandable on its own and have one clear, undisputed answer. Keep each question under 30 words, and never hint at the answer. Exactly 4 must have the answer YES and 4 the answer NO, in mixed order.
Use exactly this format, one block per question, with nothing else:
Q: question
ANSWER: YES or NO"""

def prompts(seed):
    R = random.Random(seed); every = [(t, k, l, v, g) for t in SCIENCE + GENERAL for k in ("list", "yesno") for l in LANG for v in LEVEL for g in ANGLE]; R.shuffle(every)
    # science more often than general knowledge per topic, lists three times as often as yes-no, Spanish as often as English
    w = lambda x: (1 if x[0] in SCIENCE else .6) * (1 if x[1] == "list" else .33)
    return [x for x in every if R.random() < w(x)]

def parse(r):
    t = re.sub(r"\*\*", "", r["text"])
    for b in re.split(r"\n(?=\s*Q\s*:)", "\n" + t):
        q = re.search(r"Q\s*:\s*(.+)", b)
        if not q: continue
        if r["kind"] == "yesno":
            a = re.search(r"ANSWER\s*:\s*(YES|NO|S[IÍ])\b", b, re.I)
            if a: yield q[1].strip(), a[1].upper() != "NO", None
        else:
            g, w = re.findall(r"RIGHT\s*:\s*(.+)", b), re.findall(r"WRONG\s*:\s*(.+)", b); clean = lambda s: s.strip().rstrip(".").strip()
            if len(g) == 1 and len(w) == 3 and len({clean(x).lower() for x in g + w}) == 4: yield q[1].strip(), clean(g[0]), [clean(x) for x in w]

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", default="data-gen"); p.add_argument("--minutes", type=float, default=60); p.add_argument("--batch", type=int, default=28); p.add_argument("--server", default="http://127.0.0.1:8099"); p.add_argument("--seed", type=int, default=0); p.add_argument("--spec", action="store_true"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    raw = f"{a.out}/raw.{a.seed}.jsonl"
    if a.spec:
        R = random.Random(20270103); rows, seen, c = [], set(), collections.Counter(); norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
        for f in sorted(x for x in os.listdir(a.out) if x.startswith("raw.")):
            for r in map(json.loads, open(f"{a.out}/{f}")):
                for q, g, wrong in parse(r):
                    if norm(q) in seen or not 15 < len(q) < 400: c["repeated or odd length"] += 1; continue
                    if re.search(r"\b(all|none|both) of the\b|\b(todas|ninguna) (de )?(las|los)\b", " ".join([str(g), *(wrong or [])]), re.I): c["vague option"] += 1; continue
                    if wrong and max(map(len, [g, *wrong])) > 90 or re.search(r"(false|true|incorrect|wrong|falso|verdadero|incorrect[oa]) (because|porque|ya que)", " ".join([q, str(g), *(wrong or [])]), re.I): c["long or explained"] += 1; continue
                    if wrong is None and not q.rstrip().endswith("?"): c["not a question"] += 1; continue
                    seen.add(norm(q)); o, ab = None, False
                    if wrong:
                        o = R.sample(wrong, R.choice((2, 3, 3))) + [g]; R.shuffle(o); ab = R.random() < .2
                        if R.random() < .08: o.remove(g); g, ab = None, True
                    s = "sci" if r["topic"] in SCIENCE else "gen"; t = f"{s}_{r['kind']}"; rows.append(dict(task=t, lang=r["lang"], ctx="", q=q, gold=g, choices=o, abstain=ab, tr=False, held_out=False)); c[t, r["lang"]] += 1
        for f in ("spec.jsonl", "spec.es.jsonl"):
            with open(f"{a.out}/{f}", "w") as h: h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print("SPEC", len(rows), dict(c)); raise SystemExit
    # llama-server answers many prompts at once; see run.ps1 for how it is started
    import concurrent.futures as cf, threading, urllib.request
    todo = list(enumerate(prompts(a.seed))); done = {json.loads(l)["i"] for l in open(raw)} if os.path.exists(raw) else set(); lock = threading.Lock(); t0 = time.time(); n = k = 0; todo = [x for x in todo if x[0] not in done]
    print(f"{len(todo)} prompts left, {len(done)} done", flush=True)
    def ask(x):
        global n, k
        i, (t, kind, l, v, g) = x
        if time.time() - t0 > a.minutes * 60: return
        body = dict(messages=[{"role": "user", "content": (LIST if kind == "list" else YESNO).format(level=v, topic=t, angle=g, lang=LANG[l])}], max_tokens=600, temperature=.9, top_p=.95, seed=a.seed * 100000 + i)
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"{a.server}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
        with lock:
            h.write(json.dumps(dict(i=i, topic=t, kind=kind, lang=l, level=v, angle=g, text=r["choices"][0]["message"]["content"]), ensure_ascii=False) + "\n"); h.flush(); n += r["usage"]["completion_tokens"]; k += 1
            if k % 100 == 0: print(f"{k}/{len(todo)} {time.time()-t0:.0f}s {n/(time.time()-t0):.0f} tok/s", flush=True)
    with open(raw, "a") as h, cf.ThreadPoolExecutor(a.batch) as pool: list(pool.map(ask, todo))
    print("GENERATED", k, flush=True)
