# Two games for juan-nano

juan-nano plays, and you watch it live in your browser. The games run at their own speed: if the answer is late, the foal falls and the demon bites.

## Start them

You need Python, [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [model file](https://huggingface.co/PolloScript/juan-nano/resolve/main/juan-nano.Q8_0.gguf). From the folder of the repository:

```bash
python3 games/flappy.py --gguf juan-nano.Q8_0.gguf --server llama-server
```

Doom also needs Python 3.11 or later and [ViZDoom](https://github.com/Farama-Foundation/ViZDoom), which brings its own free graphics. You do not need the original game.

```bash
python3 -m venv .venv
.venv/bin/pip install vizdoom
.venv/bin/python games/doom.py --gguf juan-nano.Q8_0.gguf --server llama-server
```

The page opens by itself at `http://127.0.0.1:8100`, and only your computer can see it. Ctrl+C closes everything.

| Option | What it does |
|---|---|
| `--gpu` | uses the graphics card |
| `--threads 4` | processor threads for the model, 6 unless you say otherwise |
| `--port 8200` | another port for the page |
| `--no-browser` | does not open the page |
| `--map defend_the_center` | Doom only: enemies from every side |
| `--pistol` | Doom only: the gun and the bullets of the map |
| `--seed 3` | Doom only: the same enemies each time you start it |

## Who does what

juan-nano reads text. It does not see the picture, so the code puts the game into words, and the model decides.

**Flappy Bird**

- The code asks `Is 501 greater than 470?`: the height of the foal and the height to keep, in pixels from the top.
- YES is a flap. NO is nothing.

**Doom**

- The code reads the state of the game and writes where the nearest enemy is: `The nearest enemy is an imp, far to the right.`
- The model picks one of three: turn left, turn right or shoot.
- The code sets how far to turn, which is the distance to that enemy on screen. The player does not walk.
- It plays with a shotgun and endless shells, unless you ask for `--pistol`.

So this is no proof that a 0.6B model understands Doom. It shows a model that decides in real time, many times a second, on an ordinary computer.

## How well it plays

Mostly, as well as your computer is fast. In 629 comparisons of two heights like those of Flappy Bird it made no mistake: the foal falls when the answer comes late.

| On | Game | Result |
|---|---|---|
| Ryzen 7 5825U, 6 threads | Flappy Bird | 72 pipes in 87 seconds, and still in the air |
| Ryzen 7 5825U, 6 threads | Doom | 23 and 7 kills |
| Core i5-11400H, 6 threads | Doom | 13 kills |
| RTX 3050 Ti Laptop | Doom | 35 kills |

These are one or two games each, to give an idea, not a benchmark. Flappy Bird has wider gaps and a slower fall here than in the trailer, so that slower computers can play too.

Tested on Linux. Windows and Mac should work, but nobody has tried them yet.

## Credits

[ViZDoom](https://github.com/Farama-Foundation/ViZDoom) runs Doom, with the graphics of [Freedoom](https://freedoom.github.io). The letters are [Alfa Slab One](https://fonts.google.com/specimen/Alfa+Slab+One) and [JetBrains Mono](https://www.jetbrains.com/lp/mono/), under the SIL Open Font License; the texts of the licence are in [`web/fonts`](web/fonts).
