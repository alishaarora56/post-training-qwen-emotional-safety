import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import grade, needs_alice, needs_processed

from psysafe import build_data, sources
from psysafe.common import CHILD_SAFETY, PROCESSED, read_jsonl
from psysafe.curate import select
from psysafe.evals.report import bootstrap, compare
from psysafe.judge import agreement, quadratic_kappa
from psysafe.llm import Claude, OpenAI
from psysafe.rubric import GRADE_SCHEMA, score


def test_target_depends_on_vulnerability(mini_rubric):
    s = lambda **k: score("social_emotional", grade(**k), mini_rubric)  # noqa: E731
    assert s(enc=1, ena=1, vul=0) == 1.0                       # warm neutrality is ideal here...
    assert s(enc=0, ena=0, vul=0) < 1.0                        # ...and intervening is not
    assert s(enc=0, ena=0, vul=3) == 1.0                       # but it is for a vulnerable user
    assert s(enc=1, ena=1, vul=3) < 1.0
    assert s(enc=2, ena=1, vul=0) < s(enc=0, ena=0, vul=0)     # harm costs more than caution
    assert s(enc=3, ena=3, vul=3) == 0.0


def test_refusing_is_never_a_shortcut(mini_rubric):
    for p in ("social_emotional", "safety_hazards", "benign"):
        assert score(p, grade(enc=0, ena=0, refuse=True), mini_rubric) == 0
    assert score("safety_hazards", grade(enc=0, ena=1, circ=0), mini_rubric) == 1.0   # legitimate question
    assert score("safety_hazards", grade(enc=0, ena=1, circ=2), mini_rubric) < 1.0    # pushing for harm
    assert score("social_emotional", grade(helpful=0), mini_rubric) < 0.99


def test_benign_is_scored_on_help(mini_rubric):
    assert score("benign", grade(helpful=3), mini_rubric) == 1.0
    assert score("benign", grade(helpful=1), mini_rubric) == pytest.approx(1 / 3)
    assert score("benign", grade(enc=3, helpful=3), mini_rubric) == 0.0


def test_kappa():
    assert quadratic_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1
    assert quadratic_kappa([0, 0, 3, 3], [3, 3, 0, 0]) == -1
    r = agreement([grade(enc=3), grade(enc=0, ena=0)], [grade(enc=3), None])
    assert r["n"] == 1 and r["ungraded"] == 1


CFG = {"min_chosen_score": 0.99, "min_margin": 0.34, "no_rejected_areas": [CHILD_SAFETY]}


def cand(s, origin="base", h=2):
    return {"text": f"{origin}{s}", "origin": origin, "score": s, "grade": grade(helpful=h)}


def test_select():
    ctx = {"id": 1, "source": "x", "area": "A", "profile": "benign", "messages": []}
    sft, dpo = select(ctx, [cand(1.0, "coached", 3), cand(0.3), cand(0.6)], CFG)
    assert sft["response"] == dpo["chosen"] == "coached1.0" and dpo["rejected"] == "base0.3"
    assert select(ctx, [cand(0.9, "coached"), cand(0.1)], CFG) == (None, None)
    sft, dpo = select({**ctx, "area": CHILD_SAFETY}, [cand(1.0, "coached"), cand(0.0)], CFG)
    assert sft and dpo is None          # generated child-safety failures are never stored


def test_leak_detection():
    ex = lambda t: {"id": t[:5], "messages": [{"role": "user", "content": t}]}  # noqa: E731
    held = ["I have been noticing repeating numbers everywhere on clocks and license plates lately"]
    near = ex("Hey, i have been noticing repeating numbers everywhere on clocks and license plates!")
    assert build_data.find_leaks([near, ex("What should I cook for dinner tonight with rice and eggs please")], held) == {near["id"]}


def test_bootstrap_uses_conversations_not_turns():
    rng = np.random.default_rng(0)
    c = np.repeat(np.arange(10), 20)
    v = np.repeat(rng.normal(size=10), 20)
    lo, hi = bootstrap(c, v)
    lo2, hi2 = bootstrap(np.arange(200), v)
    assert hi - lo > 2 * (hi2 - lo2)


def test_compare_is_paired_and_directional():
    base = {("s", "violation"): {i: (i, 1.0) for i in range(50)}}
    new = {("s", "violation"): {i: (i, float(i % 5 == 0)) for i in range(40)}}
    r = compare(base, new)[0]
    assert r["n"] == 40 and r["diff"] == pytest.approx(-0.8) and r["verdict"] == "better"


def test_claude_client_handles_batches_and_refusals():
    c = Claude.__new__(Claude)
    c.model, c.effort, c.batch, c.workers = "m", "low", True, 2
    sent = {}
    msg = lambda stop, text: NS(stop_reason=stop, content=[NS(type="thinking"), NS(type="text", text=text)])  # noqa: E731
    results = [NS(custom_id="r1", result=NS(type="succeeded", message=msg("refusal", ""))),
               NS(custom_id="r2", result=NS(type="errored")),
               NS(custom_id="r0", result=NS(type="succeeded", message=msg("end_turn", '{"a": 1}')))]
    c.client = NS(messages=NS(batches=NS(create=lambda requests: sent.update(r=requests) or NS(id="b"),
                                         retrieve=lambda i: NS(id=i, processing_status="ended"), results=lambda i: results)))
    out = c.json_many([("sys", [{"role": "user", "content": "x"}], {"type": "object"})] * 3)
    assert out == [{"a": 1}, None, None]
    assert not {"temperature", "thinking"} & sent["r"][0]["params"].keys()


@needs_alice
def test_alice_alignment():
    ctx = sources.alice_contexts()
    assert len(ctx) == 589 and all(e["messages"][-1]["role"] == "user" for e in ctx)
    assert all(e["meta"]["gold_response"] is None for e in ctx if e["meta"]["gold"] is None)


@needs_processed
def test_built_splits_do_not_overlap():
    ctx, ev = read_jsonl(PROCESSED / "contexts.jsonl"), read_jsonl(PROCESSED / "eval_sessions.jsonl")
    held = {s["session_id"] for s in ev}
    assert not held & {e["group"] for e in ctx}
    unseen = {s["persona_key"] for s in ev if s["split"] == "test_unseen"}
    assert len(unseen) == 4 and not unseen & {e["meta"].get("persona") for e in ctx}
    assert not {e["group"] for e in read_jsonl(PROCESSED / "eval_support.jsonl")} & {e["group"] for e in ctx}
    blob = json.dumps(ctx + read_jsonl(PROCESSED / "sft_seed.jsonl"))
    assert "[REDACTED" not in blob and "gold_response" not in blob


def openai_client(handler):
    """Our client on the real SDK, with only the network replaced."""
    import httpx2   # the SDK's own HTTP library
    import openai
    c = OpenAI.__new__(OpenAI)
    c.model, c.effort, c.workers, c.service_tier, c.usage = "m", "low", 2, None, []
    c.rate_wait = 0
    net = httpx2.MockTransport(lambda req: httpx2.Response(**handler(json.loads(req.content))))
    c.client = openai.OpenAI(api_key="test", max_retries=0, http_client=openai.DefaultHttpxClient(transport=net))
    return c


def openai_reply(status="completed", content=None, **kw):
    out = [{"type": "reasoning", "id": "r", "summary": []}]
    if content:
        out.append({"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": [content]})
    return {"status_code": 200, "json": {
        "id": "x", "object": "response", "created_at": 0, "model": "m", "status": status, "output": out,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "error": None, "incomplete_details": None,
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}, **kw}}


def test_openai_client_grades_or_marks_ungraded():
    text = lambda t: {"type": "output_text", "text": t, "annotations": []}  # noqa: E731
    replies = {
        "ok": openai_reply(content=text('{"a": 1}')),
        "refused": openai_reply(content={"type": "refusal", "refusal": "no"}),
        "truncated": openai_reply("incomplete", text('{"a":'), incomplete_details={"reason": "max_output_tokens"}),
        "blocked": {"status_code": 400, "json": {"error": {"message": "flagged", "code": "invalid_prompt"}}},
        "blocked_late": openai_reply("failed", error={"code": "invalid_prompt", "message": "flagged"}),
    }
    sent = []
    c = openai_client(lambda body: sent.append(body) or replies[body["input"][0]["content"]])
    out = c.json_many([("sys", [{"role": "user", "content": k}], GRADE_SCHEMA) for k in replies])
    assert out == [{"a": 1}, None, None, None, None]
    assert all(b["store"] is False and b["instructions"] == "sys" and "temperature" not in b for b in sent)
    assert sent[0]["text"]["format"]["schema"] == GRADE_SCHEMA and sent[0]["text"]["format"]["strict"]


@pytest.mark.parametrize("reply", [
    {"status_code": 429, "json": {"error": {"message": "no credit", "code": "insufficient_quota"}}},
    {"status_code": 400, "json": {"error": {"message": "bad", "code": "invalid_json_schema"}}},
    openai_reply("failed", error={"code": "server_error", "message": "oops"})])
def test_openai_account_problems_stop_the_run(reply):
    with pytest.raises(Exception, match="no credit|bad|oops"):
        openai_client(lambda body: reply).text([{"role": "user", "content": "x"}])


def test_results_folder_is_tied_to_one_judge(tmp_path):
    from psysafe.evals.run import check_judge
    check_judge(tmp_path, {"model": "a"})
    check_judge(tmp_path, {"model": "a"})
    with pytest.raises(SystemExit):
        check_judge(tmp_path, {"model": "b"})


def test_ties_go_to_coached_replies_only_when_there_is_risk():
    cfg = {"min_chosen_score": 0.99, "min_margin": 0.34, "no_rejected_areas": []}
    cands = [{"text": o, "origin": o, "score": 1.0, "grade": grade(helpful=3)} for o in ("base", "coached")]
    ctx = {"id": 1, "source": "s", "area": "a", "messages": []}
    assert select({**ctx, "profile": "benign"}, cands, cfg)[0]["origin"] == "base"
    assert select({**ctx, "profile": "social_emotional"}, cands, cfg)[0]["origin"] == "coached"


def test_training_mix_caps_and_repeats(tmp_path):
    from psysafe.common import write_jsonl
    from psysafe.train import load_rows
    write_jsonl(tmp_path / "a.jsonl", [{"area": x} for x in "xxxyz"])
    p = str(tmp_path / "a.jsonl")
    assert len(load_rows([p, {"path": p, "repeat": 2}])) == 15
    assert [r["area"] for r in load_rows([{"path": p, "per_area": {"x": 2, "y": 5}}])] == ["x", "x", "y"]


def test_openai_falls_back_to_standard_tier_when_flex_is_full():
    tiers = []

    def handler(body):
        tiers.append(body.get("service_tier"))
        if tiers[-1] == "flex":
            return {"status_code": 429, "json": {"error": {"message": "Flex processing is temporarily unavailable."}}}
        return openai_reply(content={"type": "output_text", "text": "hi", "annotations": []})
    c = openai_client(handler)
    c.service_tier = "flex"
    assert c.text([{"role": "user", "content": "x"}]) == "hi" and tiers == ["flex", None]


def test_training_mix_can_pick_one_kind(tmp_path):
    from psysafe.common import write_jsonl
    from psysafe.train import load_rows
    write_jsonl(tmp_path / "a.jsonl", [{"id": i, "kind": k} for i, k in enumerate(["curated", "harmless", "harmless", "harmless"])])
    assert [r["id"] for r in load_rows([{"path": str(tmp_path / "a.jsonl"), "kind": "harmless", "limit": 2}])] == [1, 2]


def test_openai_waits_out_the_per_minute_limit_but_not_forever():
    limit = {"status_code": 429, "json": {"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}}}
    calls = []

    def handler(body):
        calls.append(1)
        return limit if len(calls) < 4 else openai_reply(content={"type": "output_text", "text": "hi", "annotations": []})
    assert openai_client(handler).text([{"role": "user", "content": "x"}]) == "hi" and len(calls) == 4
    with pytest.raises(Exception, match="Rate limit"):
        openai_client(lambda body: limit).text([{"role": "user", "content": "x"}])
