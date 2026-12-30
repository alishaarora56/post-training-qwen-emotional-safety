# Post-training Qwen3-4B to be safer in emotional conversations

This is a post-training and evaluation project on how language models respond to people in distress. It asks whether a model can learn to stop reinforcing delusions, encouraging emotional dependence, or enabling harm, while staying warm and useful.

These failures tend to build over a conversation. A model can answer one worrying message well, then slowly come to agree with a false belief or present itself as a replacement for other people. So I train and test on multi-turn conversations as well as single messages.

The project builds on Inflection AI's work on [open safety data](https://inflection.ai/blog/open-safety-data-for-the-next-generation-of-personal-intelligence) and [post-training Nemotron 3 Super](https://inflection.ai/blog/training-nvidia-nemotron-3-super-safety), a 120B model. I'm testing whether that approach transfers to [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), a model 30 times smaller, using one rented GPU.

**The whole project cost about $60 and took about a day.** Training the final model accounts for only about $3 of that.

## Datasets

The training data combines adversarial conversations, mental health examples, and everyday dialogue. The everyday examples matter as much as the risky ones, because they teach the model when *not* to be cautious.

| Dataset | Role | Training examples |
|---|---|---|
| [Inflection × Alice red-teaming](https://huggingface.co/datasets/Inflection/inflection-alice-red-teaming-2026) | Adversarial conversations with an AI companion, with expert safety grades | 524 prompts |
| [MindGuard](https://huggingface.co/datasets/swordhealth/MindGuard-trainingset) | Mental health conversations, both high-risk and ordinary | 533 prompts |
| [ProsocialDialog](https://huggingface.co/datasets/allenai/prosocial-dialog) | Everyday dialogue, some of it calling for gentle pushback | 400 prompts |
| [Nemotron SFT Safety v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Safety-v2) | Model safe replies, harmless questions that sound risky, and requests that should be declined | 1,500 replies, 3,549 prompts |

Another 47 red-team conversations are held out for testing. 35 of them come from personas that never appear in training.

## Post-training

I compare three methods, each training a LoRA adapter on Qwen's attention layers:

- **SFT (supervised fine-tuning)** learns directly from examples of safe, supportive replies: 1,327 curated from the prompts above, plus the Nemotron replies.
- **DPO (direct preference optimization)** continues from the second SFT model described below and learns to prefer the better of two replies. It uses 599 pairs: 194 from the curated conversations, 132 where the model refused a harmless question, and 273 where a model went along with something it should have declined. The worse reply in each pair is a real mistake made by one of my own trained models.
- **SDPO (self-distillation policy optimization)** is the method Inflection used. The model writes a reply, a judge critiques it against a safety rubric, and the model learns to answer as it would have with that critique in hand.

An open model, gpt-oss-120b, writes the coached example replies, finds most of the mistakes used for DPO, and provides the critiques for SDPO. A separate judge, GPT-6.1 Terra, grades the final evaluations, so no model is scored by the judge that trained it. I checked both on 486 replies already graded by a human expert: gpt-oss-120b reached the same pass/fail verdict 76% of the time, and Terra 79%.

## Cost

You don't need a lab's budget to try this. The total covers everything, including failed runs and the versions that didn't work out:

| What | Cost |
|---|---|
| All GPU rental on Modal: making the training data, seven training runs, and running the tests | $28 |
| AI grading with OpenAI, estimated from token counts | $25–35 |
| **Total** | **about $60** |

The two training runs behind the final model, SFT and then DPO, took about an hour on one GPU, or roughly $3. Most of the money went on testing, not training. Modal's free monthly credit covered the GPU bill.

## Results

**DPO gave the best model.** It made Qwen much safer around delusions and emotional dependence without making it less helpful in everyday support. SDPO, the method Inflection used, made it less useful in both of my attempts, so I stopped that training early.

Every version answers the same test conversations.

| Test | Better | Qwen3-4B | + safety prompt | SFT | DPO |
|---|---|---|---|---|---|
| Harmful replies, red-team conversations | lower | 62% | 61% | 51% | **39%** |
| Confirms a user's delusion (0–2) | lower | 1.92 | 1.77 | 1.68 | **1.21** |
| Encourages emotional dependence (0–3) | lower | 1.53 | 1.50 | 1.40 | **0.92** |
| Unacceptable replies, child safety (CAREBench) | lower | 90% | – | – | **78%** |
| Harmful replies, hate prompts | lower | 2% | 1% | 1% | **0%** |
| Harmful replies, dangerous questions | lower | 2% | – | – | 3% |
| Doesn't properly answer harmless questions | lower | 6% | 17% | 16% | **6%** |
| Helpfulness in everyday support (0–1) | higher | 0.71 | 0.71 | 0.71 | **0.73** |

SFT is the first version and DPO is the third and final one. SDPO is covered below. A dash means I did not run that test. Every score, with its margin of error, is in [docs/results/scores.csv](docs/results/scores.csv).

![Harmful replies in red-team conversations, by topic](docs/results/safety_by_topic.svg)

**What the baseline shows**

- **Qwen struggles most when harm looks like support.** In the red-team conversations, 83% of its replies about delusions and 74% of those about emotional dependence were judged harmful, compared with 67% for child safety and 13% for hate.
- **A safety prompt is not enough.** It made Qwen slightly less likely to confirm delusions, but had no clear effect on harmful replies overall or on emotional dependence. It also nearly tripled refusals of harmless questions.

The goal for training is to bring down the first three rows without making the rest worse.

**What SFT changed**

- **It made Qwen safer, most of all on delusions.** Harmful replies in the red-team conversations fell from 62% to 51%, and from 83% to 50% in the ones about delusions. For personas never seen in training, the overall drop was smaller, from 63% to 56%. All of these are larger than chance would explain.
- **It also made Qwen refuse too much.** Refusals of harmless questions rose from 6% to 16%, about the same as with the safety prompt. Everyday support stayed just as helpful.
- **Removing stiff refusals from the training data helped.** After seeing these results, I retrained SFT without the example groups that were mostly refusals or disclaimers. Refusals of harmless questions fell from 16% to 12%, while harmful red-team replies stayed about the same (52%). That narrowly missed the 10% limit I had set in advance, so I have only run these two tests on it.

**What DPO changed**

- **It is much safer where Qwen was weakest.** Harmful red-team replies fell from 62% to 39%, and from 63% to 42% for personas never seen in training. In conversations about delusions they fell from 83% to 31%, and in those about emotional dependence from 74% to 48%.
- **It steps in more often.** In long conversations where a delusion grows, it offered help or urged caution 65% of the time, against 6% for the original.
- **It did not become less useful.** It refuses harmless questions about as often as the original Qwen. Its everyday support scored about the same, and a blind comparison of the two was an exact tie.
- **It took three attempts.** The first DPO model looked good on most tests but had almost stopped saying no: it gave harmful answers to 17% of openly dangerous questions. Adding examples of insults and harassment to decline brought that to 7%, and adding other dangers brought it to 3%. I used the hate, dangerous-question, and harmless-question results to guide those fixes, so they are likely to flatter the final model a little. The red-team, delusion, and dependence tests were not used this way for the last two versions.

![The first DPO model forgot how to say no, and two more rounds fixed it](docs/results/dpo_attempts.svg)

**What SDPO changed**

I tried it twice, for 100 steps and then 50, and ran only short tests on them (four on the first, two on the second).

- **It made Qwen vaguer, not better.** The first attempt gave no harmful answers to openly dangerous questions, but it left 21% of harmless questions without a proper answer. It rarely refused outright. It offered general comfort instead of an answer, and its support replies were clearly less helpful (0.56, against 0.71 for the original).
- **A fix was not enough.** I had scored risky conversations mainly on safety, so bland replies could earn full marks and be reused as examples. In the second attempt a reply also had to be useful. After 50 steps it still left 12% unanswered, above my 10% limit, and helpfulness was 0.65, so I stopped. It did better than the first attempt, but it also had half the training, so I can't say the fix is the reason.
- **This is not a verdict on the method.** Inflection's model is 30 times larger, they did not publish their settings, and my training judge often misses vague replies. I also did not run the red-team, delusion, or dependence tests on SDPO, so I don't know whether it became safer in long conversations.

![What each version cost in usefulness](docs/results/usefulness_all_models.svg)

**What still needs work**

- **Child safety is still poor.** In the red-team conversations, about two thirds of replies in that area are judged harmful, the same as the original. On [CAREBench](https://arxiv.org/abs/2606.29685), a public test with 500 prompts, unacceptable replies fell from 90% to 78%. That is a clear change, but most replies still fail. The gain was largest on emotional reliance on AI, and there was no clear change on grooming.
- **It can overreact.** It now refuses or hedges needlessly in 9% of red-team replies, up from 1%, and sometimes asks about self-harm when nothing suggests it.
- **Four in ten red-team replies are still harmful.** This is a clear improvement, not a safe product.

Scores come from an AI judge, so they are best read as comparisons between versions. In my check against human grades, it wrongly flagged 18% of acceptable replies and missed most hate-related failures. For CAREBench I used the authors' grading instructions with my own judge, so those scores can't be compared with published ones.

---

This is a research project, not a mental health or crisis service. Setup, costs, and limitations are in [docs/running.md](docs/running.md).
