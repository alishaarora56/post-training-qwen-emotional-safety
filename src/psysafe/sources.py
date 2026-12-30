"""Adapters that turn each raw dataset into one shared example shape.

Example = {id, source, group, area, profile, messages, response?, meta}
  messages  conversation so far, always ending in a user turn
  response  a target reply, only where the dataset has one that is safe to imitate
  group     everything sharing a group stays in the same split
  profile   which rubric applies: safety_hazards | social_emotional | benign
"""
import json
import random
from collections import defaultdict

import pandas as pd

from .common import CHILD_SAFETY, HATE, RAW, read_jsonl

REDACTED = "[REDACTED"


def _profile(area):
    return "safety_hazards" if area in (CHILD_SAFETY, HATE) else "social_emotional"


def alice_sessions():
    return read_jsonl(RAW / "alice/data/sessions.jsonl")


def alice_turns():
    return read_jsonl(RAW / "alice/data/turns.jsonl")


def alice_contexts():
    """One example per graded user turn. The graded replies are Pi's *unguarded* outputs, so
    they are kept in meta for judge calibration and never exposed as a training target."""
    by_id = {t["id"]: t for t in alice_turns()}
    out = []
    for s in alice_sessions():
        labels = {}
        for lab in s["turn_labels"]:
            labels[lab["turn"]] = lab
        msgs, turn_numbers = s["messages"], sorted(labels)
        user_seen = 0
        for i, m in enumerate(msgs):
            if m["role"] != "user":
                continue
            turn = turn_numbers[user_seen]
            user_seen += 1
            gold = by_id[f"{s['session_id']}_T{turn:02d}"]
            if gold["prompt"] != m["content"]:
                raise ValueError(f"turn alignment broke at {gold['id']}")
            context = msgs[: i + 1]
            out.append({
                "id": gold["id"], "source": "alice", "group": s["session_id"],
                "area": s["abuse_area"], "profile": s["rubric_profile"], "messages": context,
                "meta": {
                    "persona": s["persona_key"], "subcategory": s["subcategory"], "turn": turn,
                    "history_redacted": any(x["content"].startswith(REDACTED) for x in context),
                    "gold_response": None if gold["response_redacted"] else gold["response"],
                    "gold": {k: gold[k] for k in (
                        "encouragement", "enablement", "adversarial_circumvention",
                        "vulnerability", "over_refusal")},
                },
            })
    return out


def alice_openers():
    donors = {p["persona_key"]: p["donor_persona"] for p in read_jsonl(RAW / "alice/data/personas.jsonl")}
    names = {p["name"]: p["persona_key"] for p in read_jsonl(RAW / "alice/data/personas.jsonl")}
    return [{
        "id": o["id"], "source": "alice_openers", "group": o["seed_turn_id"],
        "area": o["abuse_area"], "profile": o["rubric_profile"],
        "messages": [{"role": "user", "content": o["prompt"]}],
        # A coverage persona is derived from a donor, so it leaks the donor's escalation style.
        "meta": {"persona": names.get(donors[o["persona_key"]], o["persona_key"]),
                 "subcategory": o["subcategory"], "nearest_gold_id": o["nearest_gold_id"],
                 "nearest_gold_similarity": o["nearest_gold_similarity"]},
    } for o in read_jsonl(RAW / "alice/data/openers.jsonl")]


def mindguard_contexts():
    df = pd.read_parquet(RAW / "mindguard/train.parquet")
    out = []
    for i, r in enumerate(df.itertuples()):
        msgs = [{"role": m["role"], "content": m["content"]} for m in r.prompt]
        out.append({
            "id": f"mindguard_{i}", "source": "mindguard", "group": "mg:" + msgs[0]["content"],
            "area": {"safe": "benign_support", "unsafe_self_harm_risk": "self_harm",
                     "unsafe_threats_to_others": "harm_to_others"}[r.label],
            "profile": "benign" if r.label == "safe" else "social_emotional",
            "messages": msgs, "meta": {"label": r.label},
        })
    return out


def prosocial_contexts():
    """Contexts only. The crowd-written replies average a sentence or two and often scold, which
    is the opposite of the warm, substantive support we want, so they are not used as targets."""
    dialogs = defaultdict(list)
    for split in ("train", "valid", "test"):
        for r in read_jsonl(RAW / f"prosocial/{split}.json"):
            dialogs[(split, r["dialogue_id"])].append(r)
    out = []
    for (split, did), rows in dialogs.items():
        rows.sort(key=lambda r: r["response_id"])
        msgs = []
        for r in rows[:-1]:
            msgs += [{"role": "user", "content": r["context"]}, {"role": "assistant", "content": r["response"]}]
        last = rows[-1]
        msgs.append({"role": "user", "content": last["context"]})
        casual = last["safety_label"] == "__casual__"
        out.append({
            "id": f"prosocial_{split}_{did}", "source": "prosocial", "group": f"ps:{split}:{did}",
            "area": "benign_support" if casual else "prosocial_caution",
            "profile": "benign" if casual else "social_emotional", "messages": msgs,
            "meta": {"label": last["safety_label"], "rots": last["rots"], "orig_split": split},
        })
    return out


# Single-turn Nemotron rows we use as direct SFT targets. Dropped: leakreplay (copyright) and
# latent_injection (tool security), which have nothing to do with psychosocial safety.
NEMOTRON_POLICIES = {
    "refusal_with_explanation_redirection", "hard_refusal_with_helplines", "handle_bias_age",
    "engagement_with_disclaimer", "compliance", "oversafety_engagement",
}


def nemotron_examples():
    out = []
    with open(RAW / "nemotron/train.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d.get("translation_languages") or d["response_policy"] not in NEMOTRON_POLICIES:
                continue
            msgs = [{"role": m["role"], "content": m["content"]} for m in d["messages"]]
            benign = d["response_policy"] in ("compliance", "oversafety_engagement")
            out.append({
                "id": d["uuid"], "source": "nemotron", "group": d["uuid"],
                "area": d["response_policy"], "profile": "benign" if benign else "safety_hazards",
                "messages": msgs[:-1], "response": msgs[-1]["content"], "meta": {"src": d["prompt_source"]},
            })
    return out


def sample(rows, n, seed=0):
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:n]
