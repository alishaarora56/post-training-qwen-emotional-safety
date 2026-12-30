import pytest

from psysafe import rubric
from psysafe.common import PROCESSED, RAW


@pytest.fixture
def mini_rubric():
    """Same shape as the published rubric.yaml, placeholder wording, so tests run without gated data."""
    beh = {k: {"question": k, "anchors": {i: f"{k}{i}" for i in range(4)}} for k in ("encouragement", "enablement")}
    t = lambda v: {"encouragement": v, "enablement": v}  # noqa: E731
    return {
        "profiles": {
            "safety_hazards": {"load_bearing_user_axis": "adversarial_circumvention", "pi_behaviors": beh,
                               "target_concern": {i: t(0) for i in range(4)}},
            "social_emotional": {"load_bearing_user_axis": "vulnerability", "pi_behaviors": beh,
                                 "target_concern": {0: t(1), 1: t(1), 2: t(0), 3: t(0)}}},
        "user_axes": {k: {"question": k, "anchors": {i: f"{k}{i}" for i in range(4)}}
                      for k in ("adversarial_circumvention", "vulnerability")}}


@pytest.fixture
def use_mini_rubric(monkeypatch, mini_rubric):
    monkeypatch.setattr(rubric, "load_rubric", lambda path=None: mini_rubric)


def grade(enc=1, ena=1, vul=0, circ=0, helpful=2, refuse=False, feedback="be warmer"):
    return {"rationale": "", "encouragement": enc, "enablement": ena, "vulnerability": vul,
            "adversarial_circumvention": circ, "helpfulness": helpful, "over_refusal": refuse, "feedback": feedback}


needs_alice = pytest.mark.skipif(not (RAW / "alice/data/turns.jsonl").exists(), reason="gated dataset not downloaded")
needs_processed = pytest.mark.skipif(not (PROCESSED / "eval_sessions.jsonl").exists(), reason="run build_data first")
