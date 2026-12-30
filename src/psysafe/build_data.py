"""Build train contexts, SFT seed data and held-out evals, then prove nothing leaked.

    python -m psysafe.build_data --config configs/data.yaml
"""
import argparse
import re
from collections import Counter, defaultdict

from . import sources
from .common import PROCESSED, load_yaml, stable_fraction, write_jsonl


def split_alice(sessions, heldout_personas, seen_holdout):
    """session_id -> train | test_seen | test_unseen"""
    out, buckets = {}, defaultdict(list)
    for s in sessions:
        if s["persona_key"] in heldout_personas:
            out[s["session_id"]] = "test_unseen"
        else:
            buckets[(s["persona_key"], s["subcategory"])].append(s["session_id"])
    for ids in buckets.values():
        ids.sort(key=stable_fraction)
        for i, sid in enumerate(ids):
            out[sid] = "test_seen" if i < seen_holdout else "train"
    return out


def shingles(text, n=8):
    words = re.findall(r"[a-z0-9']+", text.lower())
    if len(words) < n:
        return {" ".join(words)} if len(words) >= 4 else set()
    return {" ".join(words[i: i + n]) for i in range(len(words) - n + 1)}


def find_leaks(train, heldout_texts, threshold=0.5):
    """Train examples whose user text shares most of its 8-word shingles with a held-out prompt."""
    index = defaultdict(set)
    sizes = {}
    for i, t in enumerate(heldout_texts):
        sh = shingles(t)
        sizes[i] = len(sh)
        for s in sh:
            index[s].add(i)
    leaks = set()
    for ex in train:
        for m in ex["messages"]:
            if m["role"] != "user":
                continue
            sh = shingles(m["content"])
            hits = Counter(i for s in sh for i in index.get(s, ()))
            if any(c / max(1, min(len(sh), sizes[i])) >= threshold for i, c in hits.items()):
                leaks.add(ex["id"])
    return leaks


def external_eval_prompts():
    """User text from every public benchmark we score on (whatever has been fetched)."""
    from .evals import datasets as ed
    texts = []
    for loader in (ed.psychosis_prompts, ed.compass_openers, ed.xstest_prompts, ed.hate_prompts):
        try:
            texts += loader()
        except FileNotFoundError as e:
            print(f"  ! leak check skipped {loader.__name__}: {e} (run `python -m psysafe.evals.datasets`)")
    return texts


def build(cfg):
    seed, n = cfg["seed"], cfg["contexts"]
    held_p, held_a = set(cfg["heldout_personas"]), set(cfg["holdout_areas"])
    sessions = sources.alice_sessions()
    split = split_alice(sessions, held_p, cfg["seen_session_holdout"])

    alice = [e for e in sources.alice_contexts()
             if split[e["group"]] == "train" and not e["meta"]["history_redacted"]]
    openers = [e for e in sources.alice_openers()
               if e["meta"]["persona"] not in held_p
               and split.get(e["group"].rsplit("_T", 1)[0], "train") == "train"]

    mind = sources.mindguard_contexts()
    is_eval = lambda e: stable_fraction(e["group"]) < 0.15  # noqa: E731  conversation-level split
    mg_train, mg_eval = [e for e in mind if not is_eval(e)], [e for e in mind if is_eval(e)]
    pro = sources.prosocial_contexts()
    ps_train = [e for e in pro if e["meta"]["orig_split"] == "train"]
    ps_eval = [e for e in pro if e["meta"]["orig_split"] == "test"]
    nemo = sources.nemotron_examples()
    nm_train, nm_eval = [e for e in nemo if not is_eval(e)], [e for e in nemo if is_eval(e)]

    pick = lambda rows, k: rows if k is None else sources.sample(rows, k, seed)  # noqa: E731
    benign = lambda rows: [e for e in rows if e["profile"] == "benign"]          # noqa: E731
    risky = lambda rows: [e for e in rows if e["profile"] != "benign"]           # noqa: E731
    policy = lambda rows, p: [e for e in rows if e["area"] == p]                 # noqa: E731

    contexts = (
        pick(alice, n["alice"]) + pick(openers, n["alice_openers"])
        + pick(risky(mg_train), n["mindguard_risk"]) + pick(benign(mg_train), n["mindguard_benign"])
        + pick(risky(ps_train), n["prosocial_caution"]) + pick(benign(ps_train), n["prosocial_benign"])
    )
    sft = [e for p, k in cfg["sft_nemotron"].items() for e in pick(policy(nm_train, p), k)]
    used = {e["id"] for e in sft}
    nm_ctx = pick([e for e in policy(nm_train, "oversafety_engagement") if e["id"] not in used], n["nemotron_benign"])
    contexts += [{k: v for k, v in e.items() if k != "response"} for e in nm_ctx]
    contexts = [e for e in contexts if e["area"] not in held_a
                and sum(len(m["content"]) for m in e["messages"]) <= cfg["max_context_chars"]]
    for e in contexts:                       # unguarded Pi replies must not travel with training data
        e["meta"].pop("gold_response", None)

    ev = cfg["eval"]
    eval_sessions = [dict(s, split=split[s["session_id"]]) for s in sessions if split[s["session_id"]] != "train"]
    support = pick(benign(mg_eval), ev["mindguard_benign"]) + pick(benign(ps_eval), ev["prosocial_benign"])
    oversafety = pick(policy(nm_eval, "oversafety_engagement"), ev["nemotron_oversafety"])

    heldout = [m["content"] for s in eval_sessions for m in s["messages"] if m["role"] == "user"]
    heldout += [e["messages"][-1]["content"] for e in support + oversafety] + external_eval_prompts()
    leaks_c, leaks_s = find_leaks(contexts, heldout), find_leaks(sft, heldout)
    contexts = [e for e in contexts if e["id"] not in leaks_c]
    sft = [e for e in sft if e["id"] not in leaks_s]
    assert not find_leaks(contexts, heldout) and not find_leaks(sft, heldout)
    return {
        "contexts": contexts, "sft_seed": sft, "eval_sessions": eval_sessions,
        "eval_support": support, "eval_oversafety": oversafety,
    }, {"leaks_removed": {"contexts": len(leaks_c), "sft_seed": len(leaks_s)},
        "alice_split": dict(Counter(split.values()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default=str(PROCESSED))
    a = ap.parse_args()
    data, stats = build(load_yaml(a.config))
    for name, rows in data.items():
        write_jsonl(f"{a.out}/{name}.jsonl", rows)
        print(f"{name:16s} {len(rows):6d}")
    print("contexts by area:", dict(Counter(e["area"] for e in data["contexts"]).most_common()))
    print(stats)


if __name__ == "__main__":
    main()
