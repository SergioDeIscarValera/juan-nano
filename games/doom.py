"""juan-nano plays Doom, live in your browser. The game never waits for it. Needs Python 3.11 or later, llama-server and ViZDoom, which brings the free graphics of Freedoom.
  pip install vizdoom
  python3 games/doom.py --gguf juan-nano.Q8_0.gguf --server llama-server [--gpu]"""
import io, json, math, os, random, tempfile, threading, time
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
from juan import Juan, arguments, watch

p = arguments(__doc__); p.add_argument("--map", default="defend_the_line", choices=["defend_the_line", "defend_the_center"]); p.add_argument("--seed", type=int, help="the same seed brings the same enemies"); p.add_argument("--pistol", action="store_true", help="the gun and the bullets of the map, instead of a shotgun with endless shells")
a = p.parse_args()
try: import pygame, vizdoom as vzd
except ImportError: raise SystemExit("ViZDoom is missing. Install it with: pip install vizdoom")

W, H, FPS = 1280, 960, 35; KEYS = ["Turn left", "Turn right", "Shoot"]; QUESTION = "What should the player do?"
NAMES = {"Demon": "demon", "DoomImp": "imp", "ZombieMan": "zombie", "ShotgunGuy": "zombie soldier", "MarineChainsawVzd": "marine with a chainsaw", "ChaingunGuy": "gunner", "Cacodemon": "cacodemon", "HellKnight": "hell knight"}


def words(state):
    """Puts the scene into words: the nearest enemy, which is the tallest on screen, and its side. The model reads this; it does not see the picture."""
    seen = sorted((l for l in state.labels if l.object_name in NAMES and l.height > 12), key=lambda l: -l.height)
    if not seen:
        me = next((o for o in state.objects if o.name == "DoomPlayer"), None); far = [o for o in state.objects if o.name in NAMES]
        if not me or not far: return "No enemies in sight.", None
        o = min(far, key=lambda o: math.hypot(o.position_x - me.position_x, o.position_y - me.position_y)); d = (math.degrees(math.atan2(o.position_y - me.position_y, o.position_x - me.position_x)) - me.angle + 180) % 360 - 180
        return f"Doom. The nearest enemy is out of view, {'to the left' if d > 0 else 'to the right'}.", None
    l = seen[0]; off = l.x + l.width / 2 - W / 2; name = NAMES[l.object_name]
    side = "straight ahead, in the crosshair" if abs(off) < max(l.width * .32, 14) else ("far " if abs(off) > W / 4 else "") + ("to the left" if off < 0 else "to the right")
    return f"Doom. The nearest enemy is {'an' if name[0] in 'aeiou' else 'a'} {name}, {side}.", dict(x=l.x, y=l.y, w=l.width, h=l.height, off=off)


class Play:
    """Two threads: the game, at its 35 steps a second, and the questions, one after another and always about the newest step."""

    def __init__(self, game, juan):
        self.game, self.juan = game, juan; self.change = threading.Condition(); self.stop = False; self.looked = 0.
        self.n = self.round = self.best = 0; self.asks = []; self.picture = None; self.view = {}; self.now = self.key = None; self.fresh = threading.Event()
        self.threads = [threading.Thread(target=self.run, args=(f,), daemon=True) for f in (self.play, self.think)]; [t.start() for t in self.threads]

    def run(self, work):
        try: work()
        except Exception:   # Ctrl+C also closes the game and llama-server, perhaps before this program: then it is not an error
            for _ in range(20):
                if self.stop: return
                time.sleep(.1)
            raise

    def think(self):
        while not self.stop:
            if not self.fresh.wait(.2): continue
            self.fresh.clear(); round_, text, box, turned = self.now; answer, share, ms = self.juan.ask(QUESTION, KEYS, text)
            if round_ != self.round: continue
            self.asks.append(dict(text=text.removeprefix("Doom. "), answer=answer, p=round(share, 4), ms=round(ms, 1))); self.key = (answer, box, turned)

    def show(self, state, box, over=False):
        kills, health = (int(x) for x in state.game_variables); self.best = max(self.best, kills)
        with self.change: self.n += 1; self.picture = state.screen_buffer.tobytes(); self.view = dict(n=self.n, round=self.round, kills=kills, health=health, box=box, over=over, best=self.best); self.change.notify_all()

    def play(self):
        while not self.stop:
            self.game.new_episode(); self.round += 1; self.asks = []; self.key = None; last = None
            if not a.pistol: self.game.send_game_command("give shotgun"); self.game.send_game_command("sv_infiniteammo 1")
            turn = shoot = turned = 0; due = time.perf_counter()
            while not self.stop and not self.game.is_episode_finished():
                while time.perf_counter() - self.looked > 1 and not self.stop: time.sleep(.05); due = time.perf_counter()   # nobody is watching: pause
                due = max(due + 1 / FPS, time.perf_counter() - .1); time.sleep(max(0, due - time.perf_counter())); last = state = self.game.get_state(); text, box = words(state)
                self.show(state, box); self.now = (self.round, text, box, turned); self.fresh.set(); key, self.key = self.key, None
                if key:
                    answer, seen, before = key
                    # the model picks the key; how far to turn is the distance on screen, as with a mouse, minus what it has turned since the question
                    if answer == "Shoot": turn, shoot = 0, 3
                    else:
                        side = -1 if answer == "Turn left" else 1; shoot = 0; turn = side * (math.degrees(math.atan(abs(seen["off"]) / (W / 2))) if seen else 25) - (turned - before); turn = turn if turn * side > 0 else 0
                step = max(-9, min(9, turn)); turn -= step; turned += step; self.game.make_action([step, 1 if shoot > 0 else 0]); shoot -= 1
            if last and not self.stop: self.show(last, None, over=True); print(f"Game {self.round}: {self.view['kills']} kills, {len(self.asks)} decisions", flush=True); time.sleep(3)

    def frame(self, query, body):
        """Waits for a step that the page has not seen, and sends its picture with what the panel needs in a header."""
        seen = int(query["n"][0]); self.looked = time.perf_counter()
        with self.change: self.change.wait_for(lambda: self.n > seen or self.stop, timeout=.8); picture, view = self.picture, self.view
        if not picture: return "text/plain", b"", ()
        out = io.BytesIO(); pygame.image.save(pygame.image.frombuffer(picture, (W, H), "RGB"), out, "frame.jpg"); asks = self.asks
        return "image/jpeg", out.getvalue(), [("X-View", json.dumps(view | dict(count=len(asks), asks=asks[-12:])))]

    def close(self): self.stop = True; self.fresh.set(); [t.join(5) for t in self.threads]


juan = Juan(a); [juan.ask(QUESTION, KEYS, "Doom. The nearest enemy is an imp, to the left.") for _ in range(3)]
here = os.path.dirname(vzd.__file__); home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); os.chdir(home.name)   # ViZDoom leaves its settings in the current folder
g = vzd.DoomGame(); g.load_config(os.path.join(here, "scenarios", a.map + ".cfg")); g.set_doom_game_path(os.path.join(here, "freedoom2.wad")); g.set_seed(random.randrange(10**6) if a.seed is None else a.seed)
g.set_window_visible(False); g.set_screen_resolution(vzd.ScreenResolution.RES_1280X960); g.set_screen_format(vzd.ScreenFormat.RGB24); g.set_labels_buffer_enabled(True); g.set_objects_info_enabled(True); g.set_render_hud(True); g.set_render_crosshair(True); g.set_render_weapon(True)
g.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA, vzd.Button.ATTACK]); g.set_available_game_variables([vzd.GameVariable.KILLCOUNT, vzd.GameVariable.HEALTH]); g.set_mode(vzd.Mode.PLAYER); g.set_episode_timeout(0); g.init()
play = Play(g, juan)
try: watch(a, "doom.html", {"/frame": play.frame, "/about": lambda q, b: ("application/json", json.dumps(dict(where=juan.where, keys=KEYS, question=QUESTION)).encode(), ())})
finally:
    play.close(); juan.close(); os.chdir(here)
    try: g.close()
    except vzd.ViZDoomUnexpectedExitException: pass
    home.cleanup()
