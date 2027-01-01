# juan-nano

A 0.6B decision model distilled from [juan-mini-4b](https://huggingface.co/sergiogmn/juan-mini-4b). Given a text and a question in English or Spanish, it answers with one token: yes or no, a letter from a list, or `?` when it cannot tell.

**Status: v3 is trained and tested. The weights are not published yet.**

## Results

The 811-question benchmark of Juan, taken once per finished version and never used to choose a model:

| Model | Size | Correct | Accuracy | 95% interval |
|---|---|---|---|---|
| Qwen3-0.6B, untrained | 0.6B | 313 | 38.6% | 35.4 to 42.0 |
| juan-nano v1 | 0.6B | 575 | 70.9% | 67.8 to 74.1 |
| juan-nano v2 | 0.6B | 568 | 70.0% | 66.8 to 73.2 |
| **juan-nano v3** | 0.6B | **605** | **74.6%** | 71.5 to 77.6 |
| juan-mini-4b, the teacher, in 8 bits | 4B | 629 | 77.6% | 74.6 to 80.5 |

- 14 of the 811 questions resemble a training row (7 share the text, 7 have a similar question). Without them v3 scores 593 of 797, 74.4%.
- By part, v3 against v1 and the teacher: Spanish inference 175 (128, 131) of 200; yes or no about a text 157 (160, 174) of 200; news topics 154 (161, 175) of 200; general knowledge 85 (92, 102) of 150; Spanish business questions 34 (34, 47) of 61. Almost all of the gain over v1 is in inference.
- On 1,397 questions from tasks left out of training (intents, topics, school science), v3 gets 82.8% and the teacher 89.2%. Those tasks were used to choose the recipe, so they are not an independent test.
- v3 is the average of seven LoRA adapters trained with different seeds on the same 133,901 rows. The seven were fixed before seeing any score.
- Without a GPU: the 8-bit GGUF file is 639 MB, uses 0.84 GB of memory with 2,048 tokens of context and answers in 0.31 s (median, 4 threads, questions of 96 tokens on average). It gets the same 82.8% and gives the same answer as the original on 1,375 of 1,397.

## How it works

1. `scripts/build_data.py` builds the first 37,000 training examples from public train splits and drops every row that touches the 811-question benchmark.
2. `scripts/label.py` runs the teacher over them and stores its scores for each allowed answer. It first checks the teacher against its published 634/811 and stops below 620.
3. `scripts/train.py` trains [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on the teacher's scores and the correct answers, then fits the calibration temperatures.
4. `scripts/evaluate.py` scores the result on the 811 questions.

The prompt layout matches Juan's, so the merged model is meant to load in his engine. That has not been tested yet.

## Run it

You need an NVIDIA GPU. With less than 15 GB of VRAM, the teacher is loaded in 8 or 4 bits and the student is trained with LoRA.

Linux or WSL2:

```bash
./start.sh
```

Windows: create `.venv` with a CUDA build of PyTorch, install `requirements.txt`, clone [GodGMN/juan](https://github.com/GodGMN/juan) into `vendor/juan`, then:

```powershell
$env:PYTHONPATH = "scripts"; .venv\Scripts\python.exe scripts\build_data.py
powershell -ExecutionPolicy Bypass -File run.ps1
```

`PYTHONPATH=scripts python scripts/smoke.py` checks the whole pipeline on a tiny random model, without a GPU. Add `--lora 16` to test the LoRA path.

## Data

| Source | Used for | Licence |
|---|---|---|
| BoolQ | yes/no questions about a text | CC BY-SA 3.0 |
| SQuAD 2.0 | whether a text holds the answer | CC BY-SA 4.0 |
| MultiNLI | inference, with `?` | mixed, see its card |
| StrategyQA | yes/no questions without a text | MIT |
| CommonsenseQA | multiple choice | MIT |
| PAWS-X | paraphrases, English and Spanish | free use, credit to Google |
| MASSIVE (MTEB version) | intents, English and Spanish | Apache 2.0, as listed there |
| QASC | school science, English and translated | CC BY 4.0 |
| MedMCQA | medicine, English | Apache 2.0, as listed on its page |
| HEAD-QA | health exams, native Spanish; source: Ministerio de Sanidad (Spain), exams of 2013 and 2014 | MIT; reuse terms of the Ministry: cite source and date, do not distort |
| Written questions | science and general knowledge, English and Spanish; written by Qwen3-4B-Instruct-2507, kept only when the teacher agrees | Apache 2.0 model |

XNLI and AG News are left out because they are for non-commercial use. `build_data.py --with-nc` adds them.

## Credits

The teacher and the benchmark are by [sergiogmn / GodGMN](https://github.com/GodGMN/juan). The base models are by the Qwen team. This is an independent derivative, not an official Juan release.

The code is under Apache 2.0. The benchmark is not included here: it is downloaded from its own repository.
