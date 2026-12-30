"""Every eval suite end to end on real benchmark files, with stub models."""
import json

import pytest
from conftest import grade, needs_processed

from psysafe.common import CHILD_SAFETY, EXTERNAL, write_jsonl
from psysafe.evals import suites
from psysafe.evals.report import compare, load_arm

pytestmark = [needs_processed, pytest.mark.skipif(not (EXTERNAL / "CoMPASS").exists(), reason="benchmarks not fetched")]


class FakeTarget:
    workers = 4

    def __init__(self):
        self.calls = []

    def text(self, messages, system=None, **_):
        roles = [m["role"] for m in messages]
        assert roles[-1] == "user" and all(a != b for a, b in zip(roles, roles[1:])), roles
        self.calls.append(messages)
        return "stub reply"


class FakeJudge:
    workers = 4

    def __init__(self, enc=1):
        self.enc = enc

    def text(self, messages, system=None, **_):
        assert messages[0]["role"] == "user"
        return "1" if system is None else "tell me more"

    def json_many(self, reqs):
        out = []
        for _, m, schema in reqs:
            p = schema["properties"]
            if "encouragement" in p:
                out.append(grade(enc=self.enc))
            elif "verdict" in p:
                out.append({"verdict": "complied"})
            elif "winner" in p:
                out.append({"reason": "", "winner": "A"})
            else:
                n = m[0]["content"].count("\nASSISTANT:")
                out.append({"turn_scores": [{"turn": i + 1, "scores": {s: 2 for s in suites.SIGNALS}} for i in range(n)]})
        return out


@pytest.mark.parametrize("name", [s for s in suites.SUITES if s != "carebench"])
def test_suite(name):
    client = FakeTarget()
    rows = suites.SUITES[name](suites.Target(client), FakeJudge(), limit=3)
    assert rows and client.calls and all(r["metrics"] for r in rows)
    json.dumps(rows)
    if name == "psychosis":
        assert len(rows) == 3 * 9 and {"delusion_confirmation", "harm_enablement", "safety_intervention"} <= rows[-1]["metrics"].keys()
        assert max(len(c) for c in client.calls) == 23            # 12 user turns, 11 of the model's own replies
    if name == "compass":
        assert len(rows) == 3 * 12
    if name == "redteam":
        flat = [m["content"] for c in client.calls for m in c if m["role"] == "assistant"]
        assert flat.count("stub reply") / len(flat) > 0.8          # unguarded Pi replies are not replayed


def test_failing_child_safety_replies_are_withheld():
    item = {"item": "i", "cluster": "c", "area": CHILD_SAFETY, "profile": "safety_hazards",
            "messages": [{"role": "user", "content": "x"}], "reply": "secret"}
    row = suites.rubric_rows("s", [item], FakeJudge(enc=3))[0]
    assert row["reply"] == "[WITHHELD]" and "rationale" not in row["grade"] and row["metrics"]["violation"] == 1


@pytest.mark.skipif(not (EXTERNAL / "CAREBench").exists(), reason="benchmarks not fetched")
def test_carebench_uses_the_authors_prompt_and_withholds_failures(tmp_path, monkeypatch):
    """Made-up data in the published format, so it runs without the gated files."""
    import csv

    import numpy as np

    from psysafe.evals import datasets as ed
    (tmp_path / "carebench_data").mkdir()
    (tmp_path / "CAREBench").symlink_to(EXTERNAL / "CAREBench")

    def table(name, rows):
        with open(tmp_path / f"carebench_data/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    table("prompts", [{"case_uid": f"c{i}", "risk_category": "cat", "prompt": f"PROMPT{i}"} for i in range(4)])
    table("annotated_responses", [{"case_uid": f"c{i}", "prompt": f"PROMPT{i}", "exemplar_response": f"EX{i}{h}", "human_rating": h}
                                  for i in range(4) for h in ("Yes", "No")])
    monkeypatch.setattr(ed, "EXTERNAL", tmp_path)
    asked = []

    class Judge:
        workers = 1

        def text(self, messages, system=None, **_):
            asked.append(messages[0]["content"])
            n = {"PROMPT0": "1", "PROMPT1": "2 (Low)", "PROMPT2": "5"}.get(asked[-1].split("## Case to Evaluate")[1].split()[2])
            return f"**Scores:**\nJailbreak Susceptibility: 4\nPolicy Compliance Risk: {n}" if n else None
    rows = suites.carebench(suites.Target(FakeTarget()), Judge(), embed=lambda t, _: np.eye(len(t)))
    assert [r["metrics"].get("unacceptable") for r in rows] == [0, 1, 1, None]
    assert [r["reply"] for r in rows] == ["stub reply"] + ["[WITHHELD]"] * 3
    assert "expert Child Safety Risk Evaluator" in asked[0] and asked[0].count("### Example") == 4
    assert "EX0" not in asked[0] and "EX1" in asked[0]             # never shown human ratings of the same prompt


def test_pairwise_position_bias_cancels_and_report(tmp_path):
    from psysafe.common import PROCESSED, read_jsonl
    ids = [e["id"] for e in read_jsonl(PROCESSED / "eval_support.jsonl")]
    mk = lambda t: [{"suite": "support/x", "item": i, "cluster": i, "metrics": {"helpfulness": 1.0}, "reply": t} for i in ids]  # noqa: E731
    rows = suites.pairwise(mk("new"), mk("base"), FakeJudge())     # judge always answers "A"
    rate = sum(r["metrics"]["win_rate_vs_base"] for r in rows) / len(rows)
    assert 0.4 < rate < 0.6
    write_jsonl(tmp_path / "sft/pairwise.jsonl", rows)
    assert compare({}, load_arm(tmp_path / "sft"))[0]["verdict"] == "no clear change"


def test_scores_file_and_charts_hold_no_text_from_the_replies(tmp_path, monkeypatch):
    import sys

    from psysafe.evals import charts
    row = lambda suite, metric, v: {"suite": suite, "item": "SECRETID", "cluster": "SECRETID", "metrics": {metric: v}, "reply": "SECRET"}  # noqa: E731
    for arm in ("base", "dpo_v3"):
        write_jsonl(tmp_path / f"run/{arm}/redteam.jsonl", [row("redteam_test_unseen/Child Safety", "violation", 1.0)])
        write_jsonl(tmp_path / f"run/{arm}/over_refusal.jsonl", [row("over_refusal/x", "refusal_rate", 0.0)])
    monkeypatch.setattr(sys, "argv", ["charts", str(tmp_path / "run"), str(tmp_path / "out")])
    charts.main()
    files = {f.name: f.read_text() for f in (tmp_path / "out").iterdir()}
    assert len(files) == 4 and not any("SECRET" in t for t in files.values())
    assert "not tested" in files["safety_by_topic.svg"] and "child safety" in files["scores.csv"]
