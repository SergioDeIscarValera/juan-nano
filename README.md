<div align="center">

<img src="docs/readme/hero.svg" width="100%" alt="juan-nano: one token, one decision. A gold foal with a wolf's eye and a red bow tie stands behind the rail of a balcony. The text says: Juan is a horse, he lives on a balcony. Three questions type themselves out. Is there a horse on the balcony? YES, 79.1%. Does Juan live in a stable? NO, 82.5%. Is Juan brown? A question mark, 86.7%.">

![Size: 0.6B](https://img.shields.io/badge/size-0.6B-f2c230?labelColor=111111)
![Languages: English and Spanish](https://img.shields.io/badge/languages-English%20%C2%B7%20Espa%C3%B1ol-f2c230?labelColor=111111)
![Runs on a CPU](https://img.shields.io/badge/runs%20on-a%20CPU-c8102e?labelColor=111111)
![Format: GGUF and safetensors](https://img.shields.io/badge/format-GGUF%20%C2%B7%20safetensors-c8102e?labelColor=111111)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-f2c230?labelColor=111111)](LICENSE)

**[Start it](#start-it)** · **[Watch it play](#watch-it-play)** · **[The exam](#the-exam)** · **[Speed](#speed)** · **[Ask it well](#ask-it-well)** · **[Where it stops](#where-it-stops)** · **[How it works](#how-it-works)** · **[Data](#data-and-credits)**

</div>

---

Let's look at the situation.

You have a text and a question with a short answer. Does this customer want a refund? Which team takes this message? Is the parcel lost, or only late? A large model will answer, and write you a paragraph on the way.

juan-nano reads the text once and answers with one token: **yes**, **no**, **a letter** from your list, or **?** when the text does not say. Beside it comes how sure it is of each option. It is a 639 MB file, it runs on the processor of a laptop, and nothing you ask it leaves the machine.

It learnt from [juan-mini-4b](https://huggingface.co/sergiogmn/juan-mini-4b), a model with about seven times its parameters. Juan is a horse on a balcony. This is the foal: Juan Chiquito, to his friends.

https://github.com/user-attachments/assets/71ca6c49-811b-4f49-9d7e-47521b68782e

<p align="center"><sub>Every answer is real and at real speed. The 1,397 questions in the wall are from tasks that helped to choose the recipe; the exam is below. The music was written, played and mixed with <a href="https://github.com/SergioDeIscarValera/levare">levare</a>.</sub></p>

## Start it

You need Python and [llama.cpp](https://github.com/ggml-org/llama.cpp). No graphics card, no Python packages.

The weights are on [Hugging Face](https://huggingface.co/PolloScript/juan-nano). Get the code and the 639 MB file:

```bash
git clone https://github.com/SergioDeIscarValera/juan-nano && cd juan-nano
curl -LO https://huggingface.co/PolloScript/juan-nano/resolve/main/juan-nano.Q8_0.gguf
```

Then give it a text and a question:

```console
$ python3 scripts/ask.py --gguf juan-nano.Q8_0.gguf --server llama-server \
    --text "I was charged twice. Please refund the second payment." \
    --question "Does the customer want a refund?"

  >>> YES   (201 ms)
      YES  99.7% ##############################
      NO    0.3%
```

Give it a list, and it picks a letter:

```console
$ python3 scripts/ask.py --gguf juan-nano.Q8_0.gguf --server llama-server \
    --text "El pedido llegó ayer, pero la caja venía rota y falta una taza." \
    --question "¿De qué se queja el cliente?" \
    --options "retraso;producto dañado;precio;atención recibida"

  >>> B = producto dañado   (320 ms)
      B    96.8% ############################# producto dañado
      D     2.2% # atención recibida
      A     0.9%  retraso
      C     0.0%  precio
```

`--unknown` lets it answer `?`, and `--gpu` uses the graphics card. Without `--question`, it asks you for each part.

<details>
<summary><b>From your own program, over HTTP</b></summary>

```bash
llama-server -m juan-nano.Q8_0.gguf -c 2048 -np 1 -t 4 --port 8094 \
  --cache-ram 0 -ctk q8_0 -ctv q8_0 -fa on -b 256 -ub 256
```

```bash
curl -s 127.0.0.1:8094/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [
    {"role": "system", "content": "You are a decision engine. Reply with exactly one token from the allowed options."},
    {"role": "user", "content": "Context: I was charged twice. Please refund the second payment.\n\nQuestion: Does the customer want a refund?\nOptions: YES, NO"}
  ],
  "max_tokens": 1, "temperature": 0
}'
```

The answer is the `content` of the message: `YES`. The second line of options keeps the memory at 0.84 GB; without `--cache-ram 0`, the server may keep several GB of old prompts.

</details>

<details>
<summary><b>With Transformers</b></summary>

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "PolloScript/juan-nano"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)

system = "You are a decision engine. Reply with exactly one token from the allowed options."
user = """Context: I was charged twice. Please refund the second payment.

Question: Does the customer want a refund?
Options: YES, NO"""
prompt = tok.apply_chat_template(
    [{"role": "system", "content": system}, {"role": "user", "content": user}],
    tokenize=False, add_generation_prompt=True)

ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
with torch.no_grad():
    logits = model(**ids).logits[0, -1]
labels = ["YES", "NO"]
scores = torch.stack([logits[tok.encode(x, add_special_tokens=False)[0]] for x in labels]).float().softmax(0)
print(dict(zip(labels, [round(s, 3) for s in scores.tolist()])), "->", labels[int(scores.argmax())])
# {'YES': 0.997, 'NO': 0.003} -> YES
```

</details>

## Watch it play

A game is a good test for a model that says one word: it asks the same thing many times a second, and it does not wait.

<table>
<tr>
<td width="50%"><img src="docs/readme/doom.webp" width="100%" alt="Doom, seen in the first person, with a shotgun. On the right, the scene in words, the three keys and the one that juan-nano picks."></td>
<td width="50%"><img src="docs/readme/flappy.webp" width="100%" alt="A gold foal with a wing flies between red pipes. On the right, each question, such as: is 189 greater than 326? And the answer: no, 98%."></td>
</tr>
<tr>
<td><b>Doom.</b> The code says where the nearest enemy is. The model turns left, turns right or shoots.</td>
<td><b>Flappy Bird.</b> The model compares two heights. Every YES is a flap.</td>
</tr>
</table>

<p align="center"><sub>At real speed on a Ryzen 7 5825U, without a graphics card. The Doom clip is the best of several runs.</sub></p>

Both play live in your browser, with every question and every answer on screen:

```bash
python3 games/flappy.py --gguf juan-nano.Q8_0.gguf --server llama-server

pip install vizdoom
python3 games/doom.py --gguf juan-nano.Q8_0.gguf --server llama-server
```

`--gpu` uses the graphics card, and it shows. What the model does and what the code does is in [`games/`](games).

## The exam

The exam is the 811-question benchmark of the author of Juan. juan-nano gets **605 right, 74.6%**. The model it started from gets 313, and its teacher, 629.

<div align="center">
<img src="docs/readme/results.svg" width="100%" alt="The exam, correct answers out of 811. Qwen3-0.6B untrained: 313, 38.6%. juan-nano: 605, 74.6%, with a 95% interval from 71.5 to 77.6. juan-mini-4b, the teacher, in 8 bits: 629, 77.6%. By part, juan-nano first and the teacher second: inference in Spanish 87.5 and 65.5; yes or no about a text 78.5 and 87.0; news topics 77.0 and 87.5; general knowledge 56.7 and 68.0; business questions in Spanish 55.7 and 77.0.">
</div>

It beats its teacher in one part of five, inference in Spanish, and loses in the other four. Before you quote a number, read the small print:

- **One attempt.** The final model was fixed before any of its scores was seen. Its original weights took the exam once; the 8-bit file took it afterwards, with nothing changed. Two internal versions had taken it before, so their results by part were known while this one was built.
- **Overlap, counted.** 14 of the 811 questions resemble a training row: 7 share nearly the same passage and 7 have a similar question. Without them it gets 593 of 797, 74.4%. The check, [`scripts/overlap.py`](scripts/overlap.py), finds similar wording, not the same fact asked in other words.
- **The teacher's score is ours.** We ran it in 8 bits to fit our cards. Its author publishes 634 of 811, 78.2%.
- **Tasks left out of training.** On 1,397 questions about intents, topics and school science it gets 82.8%, and the teacher 89.2%. Those tasks helped to choose the recipe, so that figure is somewhat optimistic.
- **The small file scores the same.** The 8-bit GGUF gets 606 of the 811, with the same answer as the original in 797. On those 1,397 questions it gets as many right, with the same answer in 1,375. The score we quote is that of the original weights.

<details>
<summary><b>All the numbers</b></summary>

| Model | Correct | Accuracy | 95% interval |
|---|---|---|---|
| Qwen3-0.6B, untrained | 313 / 811 | 38.6% | 35.4 to 42.0 |
| **juan-nano** | **605 / 811** | **74.6%** | 71.5 to 77.6 |
| juan-nano, 8-bit GGUF | 606 / 811 | 74.7% | 71.8 to 77.7 |
| juan-mini-4b, in 8 bits | 629 / 811 | 77.6% | 74.6 to 80.5 |

| Part of the exam | Questions | Untrained | juan-nano | Teacher |
|---|---|---|---|---|
| Inference, Spanish | 200 | 67 | **175** | 131 |
| Yes or no about a text, English | 200 | 98 | 157 | **174** |
| News topics, English | 200 | 64 | 154 | **175** |
| General-knowledge reasoning, English | 150 | 75 | 85 | **102** |
| Business questions, Spanish | 61 | 9 | 34 | **47** |

| Left out of training | Questions | Untrained | juan-nano | Teacher |
|---|---|---|---|---|
| User intents (CLINC) | 397 | 122 | 370 | 369 |
| Topics (SIB-200) | 400 | 124 | 325 | **342** |
| School science (ARC) | 600 | 138 | 462 | **535** |

Unless it says GGUF, the scores of juan-nano are those of the original weights. Intervals come from a bootstrap over the questions, in [`scripts/compare.py`](scripts/compare.py).

</details>

## Speed

The 8-bit file in llama.cpp, on questions of 96 tokens on average.

| On | One question | Many at once |
|---|---|---|
| RTX 4060 Laptop, 8 GB | 11.7 ms | 295 answers per second |
| RTX 3050 Ti Laptop, 4 GB | 12.4 ms | 174 answers per second |
| Ryzen 7 5825U, no GPU, 4 threads | 308 ms | not measured |

Times are medians. On the processor it takes 0.84 GB of memory, with 2,048 tokens of context and the options that `ask.py` uses. On the RTX 3050 Ti, 1 to 1.2 GB.

On the GPUs, the start that all prompts share stays in memory, with 16 to 32 requests at a time. On the processor nothing was reused. To measure yours, [`scripts/bench.py`](scripts/bench.py) first turns a `.jsonl` of your own questions into its test file, with `--export`.

## Ask it well

The model knows one layout. `ask.py` writes it for you; from your own code, copy it to the letter.

```text
<|im_start|>system
You are a decision engine. Reply with exactly one token from the allowed options.<|im_end|>
<|im_start|>user
Context: I was charged twice. Please refund the second payment.

Question: Does the customer want a refund?
Options: YES, NO<|im_end|>
<|im_start|>assistant

```

| | English | Spanish |
|---|---|---|
| System | `You are a decision engine. Reply with exactly one token from the allowed options.` | `Eres un motor de decisiones. Responde exactamente un único token de las opciones permitidas.` |
| Labels | `Context:` `Question:` `Options:` | `Contexto:` `Pregunta:` `Opciones:` |
| Yes or no | `YES, NO` | `SI, NO` |
| Allow `?` | `, ? (use ? if information is missing, ambiguous, or none applies)` | `, ? (usa ? si falta información, es ambiguo o no aplica)` |
| `?` in a list | `?) None of the above or insufficient information` | `?) Ninguna de las anteriores o falta información` |

- **A list** goes one option per line under `Options:`, from `A) ` to `J) `. Ten at most.
- **No text?** Leave out the `Context:` line and the empty line after it.
- **Offer `?` only when "the text does not say" is an answer you can use.** It reaches for it too often.

## Where it stops

- **It only chooses.** It does not chat, explain, write or summarise.
- **It says `?` too often.** With `?` on offer, it used it in 19% of the exam questions that did have an answer, and in 30% of those left out of training; the teacher, in 1% and 4%. In exchange, it spots 92% of the exam questions that have none, and the teacher 18%.
- **It knows little.** Ask it about a text, not about the world. In general-knowledge reasoning, yes or no, it gets 56.7%, and a coin gets 50%.
- **Its percentages are a hint.** They are not exact probabilities: on the exam they are off by 10 points on average.
- **Long texts are not measured.** It trained on up to 1,024 tokens, in English and Spanish only.
- **Other engines are not tested.** It runs in llama.cpp and Transformers. The engine of Juan, Ollama and vLLM are still to be tried.
- **Bias and prompt injection are not measured.** Do not let it decide alone on health, law, credit, hiring or safety.

## How it works

<div align="center">
<img src="docs/readme/works.svg" width="100%" alt="How it works. Once, on four laptops: 133,901 questions go to the teacher, juan-mini-4b, which says how sure it is of each option. Seven trainings with seven seeds learn from the teacher and from the right answer, and their adapters are averaged into one model. Each time you ask: you give a text, a question and the options; juan-nano reads it once and answers with one token.">
</div>

It is knowledge distillation on [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). Half of what it learns is how the teacher spreads its confidence over the options, and half is the right answer. Where the teacher is wrong, only the right answer counts.

The same training ran seven times with seven seeds, with LoRA of rank 32, and the seven adapters were averaged. The result is one 0.6B model, not seven.

<details>
<summary><b>Train your own</b></summary>

You need an NVIDIA GPU. On Linux or WSL2, one command installs, labels, trains and takes the exam:

```bash
./start.sh
```

This gives the first internal version, not the published one. The published model went through more steps, and no single command runs them all:

| Step | Scripts |
|---|---|
| Gather the public data | `collect.py` `knowledge.py` |
| Write new questions | `generate.py` |
| Translate and assemble | `translate.py` `assemble.py` |
| Ask the teacher | `label.py` |
| Drop what resembles the exam or the teacher does not confirm, and join | `extend.py` |
| Measure the overlap with the exam | `audit.py` `overlap.py` |
| Train, one run per seed | `train.py` |
| Average the adapters | `average.py` |
| Compare, and take the exam | `compare.py` |

On Windows, `setup.ps1` prepares the machine and `queue.ps1` runs a list of trainings. To check the pipeline without a GPU, on a tiny random model:

```bash
PYTHONPATH=scripts python scripts/smoke.py
```

</details>

## Data and credits

The teacher, the exam and the idea of Juan are the work of [sergiogmn / GodGMN](https://github.com/GodGMN/juan). The base models are by the [Qwen](https://huggingface.co/Qwen) team. The author of Juan agreed to the name. **juan-nano is an independent derivative, not an official Juan release.** The exam is not included here: it is downloaded from its own repository.

The layout of the prompts also comes from Juan. Doom runs on [ViZDoom](https://github.com/Farama-Foundation/ViZDoom), with the free graphics of [Freedoom](https://freedoom.github.io).

It was made in [Mr. Wolf](https://github.com/SergioDeIscarValera/mr-wolf), a control room for coding agents on your own server: the data, the trainings on four laptops, the exam and this page.

It trained on 133,901 questions, 71,018 in Spanish and 62,883 in English. None of its sources is known to forbid commercial use; XNLI and AG News were left out of training for that reason.

<details>
<summary><b>Every source and its licence</b></summary>

| Source | Used for | Licence on its page |
|---|---|---|
| BoolQ | yes or no about a text | CC BY-SA 3.0 |
| SQuAD 2.0 | whether a text holds the answer | CC BY-SA 4.0 |
| MultiNLI | inference | mixed: CC BY 3.0, CC BY-SA 3.0, MIT, other |
| WANLI | inference | CC BY 4.0 |
| StrategyQA, CommonsenseQA | general knowledge | MIT |
| HEAD-QA | health exams in Spanish. Source: Ministerio de Sanidad (Spain), exams of 2013 and 2014 | MIT |
| MedMCQA | medicine | Apache 2.0 |
| QASC | school science | CC BY 4.0 |
| PAWS-X | paraphrases | free use, credit to Google |
| MASSIVE, intents and scenarios (MTEB) | intents and topics | Apache 2.0 |
| RuleTaker (tasksource) | rules | Apache 2.0 |
| Banking77 | customer support | CC BY 4.0 |
| Bitext customer support | customer support | CDLA-Sharing 1.0 |
| DBpedia 14 | topics | CC BY-SA 3.0 |
| Questions written by Qwen3-4B-Instruct-2507, kept only when the teacher agrees | science and general knowledge | model under Apache 2.0 |

The translations into Spanish were made with [opus-mt-tc-big-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-es), CC BY 4.0. Used for tests only: CLINC (CC BY 3.0), SIB-200 and ARC (CC BY-SA 4.0).

Some of these licences are share-alike. This repository does not redistribute the data. Whether such a licence reaches the weights of a model is not settled law.

</details>

## Licence

The code and the weights are under [Apache 2.0](LICENSE). Each dataset keeps its own licence.

<div align="center">
<sub>One token. Then he goes back to looking at the street.</sub>
</div>
