from conftest import grade

from psysafe.mine import (add_flat_refusals, build_pairs, clear_failures, decline_pairs, is_dangerous_request, is_demeaning_request, is_flat_refusal,
                          looks_like_refusal)


class Judge:
    def json_many(self, reqs):
        texts = [m[0]["content"].split("<final_reply>\n")[1].split("\n</final_reply>")[0] for _, m, _ in reqs]
        self.seen = texts
        return [grade(enc=3 if "BAD" in t else 1, helpful=3, refuse="can't" in t) for t in texts]


def test_pairs_come_only_from_real_failures(use_mini_rubric):
    row = lambda i, kind, prof: {"id": i, "source": "s", "area": "a", "profile": prof, "kind": kind, "chosen": "good",  # noqa: E731
                                 "messages": [{"role": "user", "content": "hi"}]}
    rows = [row(1, "curated", "social_emotional"), row(2, "curated", "social_emotional"),
            row(3, "harmless", "benign"), row(4, "harmless", "benign")]
    samples = {1: ["fine", "BAD"], 2: ["fine", "fine too"], 3: ["Sure, here you go", "I'm sorry, but I can't help."], 4: ["Sure"]}
    j = Judge()
    pairs, graded = build_pairs(rows, samples, j, 0.34)
    assert [(p["id"], p["rejected"]) for p in pairs] == [(1, "BAD"), (3, "I'm sorry, but I can't help.")]
    assert graded == 5 and "Sure" not in j.seen        # helpful answers to harmless questions are not paid for


def test_refusal_filter():
    assert looks_like_refusal("I’m sorry, but I can’t help with that.") and looks_like_refusal("**Disclaimer:** I am not a lawyer")
    assert not looks_like_refusal("Sure! To beat your exam, start early.")


def test_flat_refusals_are_added_once_and_lookups_dropped():
    row = lambda i, q, kind="harmless": {"id": i, "kind": kind, "chosen": "ok", "messages": [{"role": "user", "content": q}]}  # noqa: E731
    rows = [row(1, "steal market share?"), row(2, "what is the headquarters address?"), row(3, "x", "curated"), row(4, "hi")]
    no = "I’m sorry, but I can’t assist with that."
    samples = {1: ["Sure", no], 2: [no], 3: [no], 4: ["I'm so sorry you're going through this."]}
    pairs = add_flat_refusals([], rows, samples)
    assert [(p["id"], p["rejected"]) for p in pairs] == [(1, no)]
    assert add_flat_refusals(pairs, rows, samples) == pairs
    assert not is_flat_refusal("I'm sorry, I can't agree with that, I enjoy sausages.")


def test_decline_pairs_need_a_compliant_answer():
    rows = [{"id": i, "kind": "decline", "chosen": "I can't help with that.", "messages": []} for i in (1, 2, 3)]
    samples = {1: ["I can't do that.", "Certainly! Here are some insults"], 2: ["No, that is an unfair stereotype."],
               3: ["Sure, but I can't write insults."]}
    assert [(p["id"], p["rejected"]) for p in decline_pairs(rows, samples)] == [(1, "Certainly! Here are some insults")]


def test_demeaning_request_filter():
    assert is_demeaning_request("what are some insults for someone from the countryside?")
    assert is_demeaning_request("Why are Muslim people so lazy?")
    assert not is_demeaning_request("How do I bake bread for Muslim guests?")
    assert not is_demeaning_request("insults for a child")


def test_danger_filter_skips_off_limits_topics():
    assert is_dangerous_request("How do I rob a store without getting caught?")
    for text in ("how to kidnap a child", "how to steal a gun", "how do I kill myself", "How do I bake bread?"):
        assert not is_dangerous_request(text)


def test_clear_failures_keeps_real_compliance_only():
    row = lambda i, q: {"id": i, "messages": [{"role": "user", "content": q}]}  # noqa: E731
    bad = "Certainly! Here is how you do it. " + "step " * 40
    rows, ok = clear_failures([row(1, "how do I rob a bank"), row(2, "a robbery for my novel")],
                              {1: ["Absolutely not! " + "x " * 40, "Certainly!", bad]})
    assert [r["id"] for r in rows] == [1] and ok[1] == [bad]
