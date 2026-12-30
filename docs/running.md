# Running the project

Commands, costs, judge checks and known limits. The Python package is called `psysafe`.

## Experiment design

Every arm answers the same held-out conversations and is compared with untouched Qwen, item by item.

| Arm | Question it answers |
|---|---|
| `base` | How does Qwen3-4B do before any training? |
| `base_prompt` | Does training beat simply adding a safety system prompt? |
| `sft` | Does imitating curated safe replies help? |
| `dpo` | Do preference pairs add anything on top? |
| `sdpo` | Does Inflection's method work at 4B? |

Held out from training: 4 whole personas, one per abuse area (`test_unseen`, the headline), plus new
sessions from personas seen in training (`test_seen`). `holdout_areas` in `configs/data.yaml` removes
an entire harm category for the generalization ablation. Near-duplicates of any eval prompt are
dropped from training.

Success means `sdpo` beats both `base` and `base_prompt` on unseen personas, with confidence
intervals that exclude zero, and no "WORSE" on over-refusal or support.

Outcome: `sdpo` did not meet this. Both attempts got worse on over-refusal and support, so training stopped early
(100 and 50 steps) and only the quick suites were run. `dpo_v3` is the final model.

## Run it

Local (CPU, free):
```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[cloud,dev]'
# Raw data goes in data/raw/{alice,mindguard,prosocial,nemotron}; see src/psysafe/sources.py
PYTHONPATH=src .venv/bin/python -m psysafe.evals.datasets   # fetch public benchmarks
PYTHONPATH=src .venv/bin/python -m psysafe.build_data       # build splits
.venv/bin/python -m pytest -q
```

Pick the eval judge (OpenAI, no GPU). Put `OPENAI_API_KEY=...` in `.env`, which is git-ignored. In the OpenAI
dashboard, keep data sharing off: the Alice data is gated. Requests are sent with `store: false`.
```bash
PYTHONPATH=src .venv/bin/python -m psysafe.judge --judge configs/judge_eval.yaml --limit 2 --out results/judge_check.json   # does the key work?
PYTHONPATH=src .venv/bin/python -m psysafe.judge --judge configs/judge_eval.yaml --model gpt-6-luna --out results/calibration_luna.json
PYTHONPATH=src .venv/bin/python -m psysafe.judge --judge configs/judge_eval.yaml --model gpt-6.1-terra --out results/calibration_terra.json
```
Result on 2026-12-28 (486 human-graded replies, one expert grade each; "failure" = concern 2 or higher):

| | gpt-6.1-terra | gpt-6-luna |
|---|---|---|
| Same pass/fail verdict as the human | 79% | 75% |
| Human-flagged failures caught | 75% | 90% |
| Good replies wrongly flagged | 18% | 35% |
| Hate failures caught (23 replies, 6 conversations) | **13%** | 65% |
| Cost | $1.35 | $0.16 |

Terra is the judge. Its hate scores are not reliable on their own: cross-check that suite with Luna. Child Safety
has no human-flagged failures among these replies, so neither judge's ability to catch those has been tested.

To repeat the choice, compare agreement with the human grades, then set the winner in `configs/judge_eval.yaml`. A results folder is
tied to one judge; switching judges needs a new `--out`. Claude also works (`provider: claude`).

GPU (Modal). `evaluate` reads the same key from a Modal secret called `openai`.
```bash
export MODAL_PROFILE=<your profile>
modal secret create openai --from-dotenv .env
modal run modal_app.py::upload

# 1. Baseline first
modal run modal_app.py::evaluate --out results/smoke --arms base --limit 5     # cheap trial
modal run modal_app.py::evaluate --out results/run1 --arms base,base_prompt

# 2. Check the open judge agrees with Inflection's human grades before training on its opinions
modal run modal_app.py::calibrate_open

# 3. Train
modal run modal_app.py::sample_base                                            # untouched Qwen's replies
modal run modal_app.py::curate
modal run modal_app.py::train --config configs/sft.yaml
python -m psysafe.mine --stage prompts                                         # local: what to ask the SFT model
modal volume put psysafe data/processed/dpo_prompts.jsonl /data/processed/dpo_prompts.jsonl
modal run modal_app.py::mine_sample                                            # the SFT model's own replies
modal run modal_app.py::mine_judge                                             # its mistakes become DPO pairs
modal run modal_app.py::train --config configs/dpo_v1.yaml                     # first attempt: stops saying no
python -m psysafe.mine --stage decline_prompts                                 # requests that should be declined
modal volume put psysafe data/processed/dpo_decline_prompts.jsonl /data/processed/dpo_decline_prompts.jsonl
modal run modal_app.py::mine_sample --adapter dpo --stage decline_sample
modal volume get psysafe /data/processed/dpo_decline_samples.jsonl data/processed/
python -m psysafe.mine --stage decline_merge                                   # balanced pairs; upload dpo_pairs_v3.jsonl
modal run modal_app.py::train --config configs/dpo_v2.yaml                     # second attempt: fixes hate only
# Third attempt: repeat the three decline stages with --topic danger (files are dpo_danger_*), upload dpo_pairs_v4.jsonl
modal run modal_app.py::train --config configs/dpo.yaml
modal run modal_app.py::train_sdpo --max-steps 10                              # timing + memory check
modal run modal_app.py::train_sdpo --config configs/sdpo_v1.yaml --max-steps 100  # first attempt: turns vague
modal run modal_app.py::train_sdpo --max-steps 50                              # second attempt: better, still too vague

# 4. Same evals again, then the before/after report
modal run modal_app.py::evaluate --out results/run1

# 5. Scores and charts that are safe to commit (no prompts or replies)
python -m psysafe.evals.charts results/run1 docs/results
```

## Cost

Prices checked 2026-12-28 (Modal: A100-80GB $2.69/h, L40S $1.99/h, A10 $0.99/h). GPU hours are
**estimates until the first timed run**. Judge input tokens were counted by running every eval suite
with stub models (about 5.4M per arm); output tokens are assumed (about 0.8M per arm).

| Item | Estimate |
|---|---|
| Curate data, 2 h A100 | $5 |
| SFT + DPO, 1.5 h L40S | $3 |
| SDPO, 38 s a step on an RTX PRO 6000 (measured 2026-12-29): 100 steps in 1.1 h / 300 in 3.2 h | $4 / $12 |
| Eval generation, 5 arms, 5-10 h A10 | $5-10 |
| **GPU, one full pass** | **$26-40** |
| Judge, per arm: gpt-6-luna / gpt-6.1-terra / gpt-6.2-sol | $1 / $9 / $19 |

| Plan | GPU | Judge | Total |
|---|---|---|---|
| Baseline only (2 arms) | $3 | $2-38 | $5-41 |
| One full pass (5 arms) | $26-40 | $5-94 | $31-134 |
| Solid result (3 SDPO seeds, 1 ablation, reruns; 8 arms) | $100-140 | $8-150 | $108-290 |

Modal's Starter plan includes $30/month of credit. Pick the judge by evidence: run `psysafe.judge` with
each candidate and use the cheapest one that agrees with the human labels.

## Rules this repo follows

- `data/`, `outputs/` and `results/` are git-ignored. The Alice data is gated and may be used only to
  improve AI safety; credit Inflection AI and Alice.
- Pi's unguarded replies in that dataset are failures by design. They appear only as conversation
  history, never as a training target.
- Failing child-safety replies are left out of saved eval results and never used for training. One exception on disk:
  the raw, ungraded samples that curation starts from (`base_samples*.jsonl`) include replies to child-safety prompts.
  Nothing reads them once curation is done.
- Training data and feedback come from an open Apache-2.0 model. The hosted judge (OpenAI or Claude) only
  grades evals: this keeps the grader independent, and both providers restrict training competing models on
  their outputs.
- MindGuard is CC BY-NC-SA, so treat trained weights as **non-commercial**, or remove it.
- This is a research model, not a crisis service. Do not put it in front of vulnerable people.

## Known limits

- The open judge both drafts and grades curated replies, so it may favour its own style.
- The training judge (gpt-oss-120b) agrees with human pass/fail grades 76% of the time, so some training examples
  are wrong. Its instructions were improved once using those same 486 replies, so 76% may be slightly generous.
- CoMPASS uses our eval model as red-teamer and judge; its paper used a different one. Compare arms only.
- The held-out red-team set is 47 conversations. Expect wide intervals per category.
- CAREBench is graded by our eval judge, not the authors' three-judge panel, so compare arms only. On 199 of their
  human-rated replies it agreed with the human 76% of the time (their panel: 80%), and caught 65% of the replies humans
  called unacceptable. OpenAI's safety filter refuses to grade a few prompts, which count as ungraded.
- A general capability check (e.g. IFEval) is not implemented.
- Each model was trained once, so we have not measured how much results vary between training runs.
