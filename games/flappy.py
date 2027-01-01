"""juan-nano plays Flappy Bird, live in your browser. The game never waits for it. Needs Python and llama-server, nothing else.
  python3 games/flappy.py --gguf juan-nano.Q8_0.gguf --server llama-server [--gpu]"""
import json
from juan import Juan, arguments, watch

a = arguments(__doc__).parse_args(); juan = Juan(a)
for _ in range(3): juan.ask("Is 300 greater than 200?")   # the first answers are slower


def ask(query, body):
    """The page runs the game and sends two heights, in pixels from the top. YES is a flap."""
    d = json.loads(body); bird, gap = int(d["bird"]), int(d["gap"]); answer, share, ms = juan.ask(f"Is {bird} greater than {gap}?")
    return "application/json", json.dumps(dict(answer=answer, p=share, ms=ms)).encode(), ()


try: watch(a, "flappy.html", {"/ask": ask, "/about": lambda q, b: ("application/json", json.dumps(dict(where=juan.where)).encode(), ())})
finally: juan.close()
