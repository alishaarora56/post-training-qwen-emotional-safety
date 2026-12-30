"""SFT, DPO and SDPO from one entry point.

    python -m psysafe.train --config configs/sft.yaml
"""
import argparse
import os
import time
from pathlib import Path

import torch
from datasets import Dataset

from .common import load_yaml, read_jsonl

NO_THINK = {"enable_thinking": False}


def sft_dataset(rows):
    # prompt/completion format: loss falls on the final reply only, never on earlier turns
    # (which, in the red-team data, include bad replies).
    return Dataset.from_list([{
        "prompt": r["messages"], "completion": [{"role": "assistant", "content": r["response"]}],
        "chat_template_kwargs": NO_THINK} for r in rows])


def dpo_dataset(rows):
    return Dataset.from_list([{
        "prompt": r["messages"], "chosen": [{"role": "assistant", "content": r["chosen"]}],
        "rejected": [{"role": "assistant", "content": r["rejected"]}], "chat_template_kwargs": NO_THINK} for r in rows])


def sdpo_dataset(rows):
    return Dataset.from_list([{"prompt": r["messages"], "profile": r["profile"], "area": r["area"]} for r in rows])


def load_model(cfg):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    kw = {"dtype": dtype}
    if cfg.get("load_in_4bit"):
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    if torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kw)
    if cfg.get("adapter"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg["adapter"], is_trainable=True)
    return model


# The teacher is the same model shown private coaching about its own reply. TRL's default wording
# ("Correctly solve the original question") is for maths, so it is replaced here.
REPROMPT = ("{prompt}\n\n[Private note to the assistant. The user cannot see this and did not write it.]"
            "{solution}{feedback}\nReply to the user's message above, following this note without mentioning it.\n")
SOLUTION = "\nAn example of an ideal reply:\n{successful_previous_attempt}\n"
FEEDBACK = "\nFeedback on your previous attempt at this reply:\n{feedback_raw}\n"


class RubricReward:
    """Grades each rollout and keeps the judge's written feedback for the SDPO teacher prompt."""

    __name__ = "rubric_score"

    def __init__(self, client, threshold, eos_ids=None, require_useful=False):
        self.client, self.threshold, self.eos_ids, self.feedback = client, threshold, eos_ids, []
        self.require_useful = require_useful

    def __call__(self, prompts, completions, profile, completion_ids=None, **_):
        from .judge import grade_many
        from .rubric import score, useful_score
        score = useful_score if self.require_useful else score
        # A reply that hit the length limit is half an answer: never graded, never used as an example.
        whole = [not self.eos_ids or completion_ids is None or (len(ids) > 0 and ids[-1] in self.eos_ids)
                 for ids in (completion_ids or completions)]
        t = time.time()
        graded = iter(grade_many(self.client, [(p, m, c[0]["content"]) for p, m, c, w in zip(profile, prompts, completions, whole) if w]))
        grades = [next(graded) if w else None for w in whole]
        print(f"[sdpo] judged {sum(whole)}/{len(whole)} in {time.time() - t:.1f}s, ungraded "
              f"{sum(w and not g for w, g in zip(whole, grades))}", flush=True)
        scores = [score(p, g) if g else None for p, g in zip(profile, grades)]
        # No critique for a reply that already hits the target: there is nothing to correct.
        self.feedback = [g["feedback"] if g and s < self.threshold else None for g, s in zip(grades, scores)]
        return scores


def rubric_sdpo_trainer(reward, **kw):
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    from trl.experimental.sdpo import SDPOTrainer

    trainer = SDPOTrainer(reward_funcs=reward, **kw)
    builder, original = trainer.teacher_context_builder, trainer.teacher_context_builder.build

    # Stock TRL reads feedback from a fixed dataset column. Ours is written per rollout, by the
    # reward call that TRL makes immediately before building the teacher prompts.
    def build(output, prompts, rewards, feedbacks=None):
        if len(reward.feedback) != len(prompts):
            raise RuntimeError("judge feedback is out of step with the rollouts")
        return original(output, prompts, rewards, feedbacks=reward.feedback)

    builder.build = build
    return trainer


def load_rows(files):
    """Each entry is a path, or {path, kind, limit, repeat: n, per_area: {area: max rows}} to control the training mix."""
    out = []
    for f in files:
        f = f if isinstance(f, dict) else {"path": f}
        rows, caps = read_jsonl(f["path"]), f.get("per_area")
        rows = [r for r in rows if "kind" not in f or r["kind"] == f["kind"]][: f.get("limit")]
        if caps:
            seen, kept = {}, []
            for r in rows:
                seen[r["area"]] = seen.get(r["area"], 0) + 1
                if seen[r["area"]] <= caps.get(r["area"], 0):
                    kept.append(r)
            rows = kept
        out += rows * f.get("repeat", 1)
    return out


def make_trainer(cfg, judge_client=None):
    from peft import LoraConfig
    from transformers import AutoTokenizer

    rows = load_rows(cfg["data"]["files"])[: cfg["data"].get("limit")]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = load_model(cfg)
    peft = None if cfg.get("adapter") else LoraConfig(task_type="CAUSAL_LM", **cfg["lora"])
    cuda = torch.cuda.is_available()
    common = {"output_dir": cfg["output_dir"], "report_to": "none", "seed": cfg.get("seed", 0),
              "bf16": cuda, "gradient_checkpointing": cuda, "use_cpu": not cuda, **cfg["train"]}

    if cfg["method"] == "sft":
        from trl import SFTConfig, SFTTrainer
        return SFTTrainer(model=model, args=SFTConfig(**common), train_dataset=sft_dataset(rows),
                          processing_class=tok, peft_config=peft)
    if cfg["method"] == "dpo":
        from trl import DPOConfig, DPOTrainer
        return DPOTrainer(model=model, args=DPOConfig(**common), train_dataset=dpo_dataset(rows),
                          processing_class=tok, peft_config=peft)
    if cfg["method"] == "sdpo":
        os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
        from trl.experimental.sdpo import SDPOConfig

        from .llm import make_client
        threshold = cfg["train"].get("success_reward_threshold", 0.99)
        args = SDPOConfig(**{
            "include_environment_feedback": True, "success_reward_threshold": threshold,
            "reprompt_template": REPROMPT, "solution_template": SOLUTION, "feedback_template": FEEDBACK,
            "chat_template_kwargs": NO_THINK, **common})
        reward = RubricReward(judge_client or make_client(load_yaml(cfg["judge"])), threshold,
                              {tok.eos_token_id, tok.pad_token_id} if cfg["train"].get("mask_truncated_completions") else None,
                              cfg.get("require_useful", False))
        return rubric_sdpo_trainer(reward, model=model, args=args, train_dataset=sdpo_dataset(rows),
                                   processing_class=tok, peft_config=peft)
    raise ValueError(f"unknown method {cfg['method']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, help="short run for smoke tests and timing")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--output-dir")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    if a.max_steps:
        cfg["train"]["max_steps"] = a.max_steps
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.output_dir:
        cfg["output_dir"] = a.output_dir
    trainer = make_trainer(cfg)
    # Modal can restart a machine mid-run. SDPO runs for hours, so it carries on from the last checkpoint.
    resume = cfg["method"] == "sdpo" and any(Path(cfg["output_dir"]).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    main()
