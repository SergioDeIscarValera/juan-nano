# juan-nano

A 0.6B decision model distilled from [juan-mini-4b](https://huggingface.co/sergiogmn/juan-mini-4b). Given a text and a question in English or Spanish, it answers with one token: yes or no, a letter from a list, or `?` when it cannot tell.

**Status: training in progress. There are no results or weights yet.**

## How it works

1. `scripts/build_data.py` builds about 37,000 training examples from public train splits and drops every row that touches the 811-question benchmark.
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

XNLI and AG News are left out because they are for non-commercial use. `build_data.py --with-nc` adds them.

## Credits

The teacher and the benchmark are by [sergiogmn / GodGMN](https://github.com/GodGMN/juan). The base models are by the Qwen team. This is an independent derivative, not an official Juan release.

The code is under Apache 2.0. The benchmark is not included here: it is downloaded from its own repository.
