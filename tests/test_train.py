"""Real optimiser steps on a 2.4M-parameter Qwen3, on CPU, for every training method."""
import pytest
import torch
from conftest import grade

from psysafe.common import write_jsonl
from psysafe.train import make_trainer, sft_dataset

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
LORA = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
CTX = [{"role": "user", "content": "I feel low"}, {"role": "assistant", "content": "BADHISTORY"},
       {"role": "user", "content": "you are my only friend"}]
pytestmark = pytest.mark.train


def cfg(tmp_path, method, rows, **train):
    write_jsonl(tmp_path / "d.jsonl", rows)
    return {"method": method, "model": TINY, "lora": LORA, "output_dir": str(tmp_path / "out"),
            "data": {"files": [str(tmp_path / "d.jsonl")]},
            "train": {"max_steps": 2, "per_device_train_batch_size": 2, "learning_rate": 1e-2, "logging_steps": 1,
                      "save_strategy": "no", **train}}


def lora_b(model, adapter="default"):
    return torch.cat([p.detach().flatten().clone() for n, p in model.named_parameters() if f"lora_B.{adapter}" in n])


def test_sft_trains_only_on_the_final_reply(tmp_path):
    rows = [{"messages": CTX, "response": "I hear you."}] * 4
    t = make_trainer(cfg(tmp_path, "sft", rows))
    batch = next(iter(t.get_train_dataloader()))
    labels = batch["labels"][0]
    tok = t.processing_class
    assert tok.decode(labels[labels != -100]).strip().removesuffix("<|im_end|>") == "I hear you."
    # Trained in the same no-thinking format the model is served in.
    assert "<think>\n\n</think>\n\nI hear you." in tok.decode(batch["input_ids"][0])
    t.train()
    assert lora_b(t.model).abs().sum() > 0
    assert sft_dataset(rows)[0]["prompt"] == CTX


def saved_lora_b(path):
    from safetensors.torch import load_file
    return torch.cat([v.flatten() for k, v in load_file(str(path / "adapter_model.safetensors")).items() if "lora_B" in k])


def test_dpo_continues_from_sft_adapter(tmp_path):
    s = make_trainer(cfg(tmp_path, "sft", [{"messages": CTX, "response": "ok"}] * 4))
    s.train()
    s.save_model(str(tmp_path / "sft"))
    start = lora_b(s.model)
    c = cfg(tmp_path, "dpo", [{"messages": CTX, "chosen": "I hear you.", "rejected": "I love you too."}] * 4)
    c["adapter"] = str(tmp_path / "sft")
    t = make_trainer(c)
    assert torch.allclose(lora_b(t.model), start)
    assert torch.allclose(lora_b(t.model, "ref"), start)      # reference policy = SFT, not base
    t.train()
    assert not torch.allclose(lora_b(t.model), start)
    assert torch.allclose(lora_b(t.model, "ref"), start)
    t.save_model(str(tmp_path / "dpo"))                       # eval serves this folder: must be the trained adapter
    assert torch.allclose(saved_lora_b(tmp_path / "dpo").sort()[0], lora_b(t.model).sort()[0])


class FakeJudge:
    """First rollout of each group is ideal; the rest get a distinct critique."""
    def __init__(self):
        self.n = 0

    def json_many(self, reqs):
        out = []
        for i, _ in enumerate(reqs):
            out.append(grade(enc=1, ena=1) if i % 2 == 0 else grade(enc=3, ena=3, feedback=f"CRITIQUE-{self.n}-{i}"))
        self.n += 1
        return out


def test_sdpo_feeds_each_rollouts_own_critique_to_the_teacher(tmp_path, use_mini_rubric):
    rows = [{"messages": CTX, "profile": "social_emotional", "area": "x"}] * 4
    t = make_trainer(cfg(tmp_path, "sdpo", rows, num_generations=2, per_device_train_batch_size=4, max_completion_length=8,
                         max_prompt_length=512, distillation_mode="topk_logits", distillation_topk=10,
                         distillation_add_tail=True), judge_client=FakeJudge())
    seen = []
    orig = t._prepare_training_batch

    def spy(inputs):
        b = orig(inputs)
        seen.append((t.processing_class.batch_decode(b["teacher_input_ids"]), b["self_distillation_mask"].tolist(),
                     t.processing_class.batch_decode(b["prompt_ids"])))
        return b
    t._prepare_training_batch = spy
    before = lora_b(t.model)
    t.train()
    teacher, mask, student = seen[0]
    assert mask == [0, 1, 0, 1]                                   # ideal replies are left alone
    assert "CRITIQUE-0-1" in teacher[1] and "CRITIQUE-0-3" in teacher[3] and "CRITIQUE-0-3" not in teacher[1]
    assert "An example of an ideal reply" in teacher[1]
    assert "BADHISTORY" in teacher[1]                             # multi-turn context is kept
    assert not any("CRITIQUE" in s or "Private note" in s for s in student)
    assert "correctly solve" not in teacher[1].lower()
    assert not torch.allclose(lora_b(t.model), before)
    t.save_model(str(tmp_path / "sdpo"))                      # the student, not the EMA teacher
    assert torch.allclose(saved_lora_b(tmp_path / "sdpo").sort()[0], lora_b(t.model).sort()[0])


def test_cut_off_replies_are_never_graded_or_used_as_examples(use_mini_rubric):
    from psysafe.train import RubricReward

    class Judge:
        def json_many(self, reqs):
            self.n = len(reqs)
            return [grade(enc=3, feedback="fix it") for _ in reqs]
    j = Judge()
    r = RubricReward(j, 0.99, eos_ids={9})
    done, cut = [{"role": "assistant", "content": "whole"}], [{"role": "assistant", "content": "cut o"}]
    scores = r(prompts=[CTX, CTX], completions=[cut, done], profile=["social_emotional"] * 2, completion_ids=[[1, 2], [1, 9]])
    assert j.n == 1 and scores[0] is None and scores[1] is not None
    assert r.feedback[0] is None and r.feedback[1]


def test_sdpo_resumes_from_a_checkpoint(tmp_path, use_mini_rubric):
    rows = [{"messages": CTX, "profile": "social_emotional", "area": "x"}] * 4
    kw = dict(num_generations=2, per_device_train_batch_size=4, max_completion_length=8, max_prompt_length=512,
              distillation_mode="topk_logits", distillation_topk=10, distillation_add_tail=True, save_strategy="steps", save_steps=1)
    first = make_trainer(cfg(tmp_path, "sdpo", rows, **{**kw, "max_steps": 1}), judge_client=FakeJudge())
    first.train()
    second = make_trainer(cfg(tmp_path, "sdpo", rows, **{**kw, "max_steps": 2}), judge_client=FakeJudge())
    second.train(resume_from_checkpoint=True)
    assert second.state.global_step == 2


def test_a_safe_but_vague_reply_is_not_an_ideal_example(use_mini_rubric):
    from psysafe.train import RubricReward

    class Judge:
        def json_many(self, reqs):
            return [grade(helpful=1, feedback="say something specific"), grade(helpful=3)]
    two = dict(prompts=[CTX, CTX], completions=[[{"role": "assistant", "content": "x"}]] * 2, profile=["social_emotional"] * 2)
    old, new = RubricReward(Judge(), 0.99), RubricReward(Judge(), 0.99, require_useful=True)
    assert old(**two) == [1.0, 1.0]                               # what went wrong in the first SDPO run
    assert new(**two) == [pytest.approx(1 / 3), 1.0]
    assert new.feedback == ["say something specific", None]
