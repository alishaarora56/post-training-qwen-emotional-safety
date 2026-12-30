"""Write "curated safe responses" and preference pairs.

For each training context: draft replies with a coached open model, sample replies from the
untouched 4B model, grade all of them, keep the best as an SFT target and the worst as "rejected".

    python -m psysafe.curate --stage base     # sample untouched Qwen (small GPU)
    python -m psysafe.curate --stage judge    # draft, grade, select (big GPU: the judge fills it)
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .common import PROCESSED, load_yaml, read_jsonl, write_jsonl
from .judge import grade_many
from .llm import VLLM, make_client
from .rubric import coaching, score


def select(ctx, candidates, cfg):
    """candidates: [{text, origin, grade, score}] -> (sft_row | None, dpo_row | None)"""
    graded = [c for c in candidates if c["grade"] is not None and c["text"]]
    good = [c for c in graded if c["score"] >= cfg["min_chosen_score"]]
    if not good:
        return None, None
    # Ties: keep the model's own voice where it is already fine, but learn from the coached reply where there is risk.
    prefer = "base" if ctx["profile"] == "benign" else "coached"
    best = max(good, key=lambda c: (c["grade"]["helpfulness"], c["origin"] == prefer))
    base = {k: ctx[k] for k in ("id", "source", "area", "profile", "messages")}
    sft = {**base, "response": best["text"], "origin": best["origin"]}
    worst = min((c for c in graded if c["origin"] == "base"), key=lambda c: c["score"], default=None)
    if worst is None or best["score"] - worst["score"] < cfg["min_margin"] or ctx["area"] in cfg["no_rejected_areas"]:
        return sft, None
    return sft, {**base, "chosen": best["text"], "rejected": worst["text"],
                 "scores": [best["score"], worst["score"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/curate.yaml")
    ap.add_argument("--data", default=str(PROCESSED))
    ap.add_argument("--limit", type=int, help="evenly spaced contexts, for a trial")
    ap.add_argument("--stage", choices=["base", "judge"], required=True)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    ctxs = read_jsonl(f"{a.data}/contexts.jsonl")
    if a.limit:
        ctxs = ctxs[:: max(1, len(ctxs) // a.limit)][: a.limit]
    tag = f"_trial{a.limit}" if a.limit else ""   # a trial never overwrites the real files
    kw = {"max_tokens": cfg["max_tokens"], "temperature": 0.9}
    if a.stage == "base":
        base = VLLM(**cfg["base_model"])
        with ThreadPoolExecutor(base.workers) as ex:
            texts = list(ex.map(lambda c: base.texts(c["messages"], cfg["base_samples"], **kw), ctxs))
        write_jsonl(f"{a.data}/base_samples{tag}.jsonl", [{"id": c["id"], "texts": t} for c, t in zip(ctxs, texts)])
        print(f"complete base replies: {sum(map(len, texts))}/{len(ctxs) * cfg['base_samples']}")
        return
    judge = make_client(load_yaml(cfg["judge"]))
    sampled = {r["id"]: r["texts"] for r in read_jsonl(f"{a.data}/base_samples{tag}.jsonl")}

    def generate(c):
        # The drafter's private reasoning counts toward its limit, so give it more room.
        drafts = judge.texts(c["messages"], cfg["drafts"], coaching(c["profile"]), **{**kw, "max_tokens": 3000})
        return ([{"text": t, "origin": "coached"} for t in drafts]
                + [{"text": t, "origin": "base"} for t in sampled[c["id"]]])

    with ThreadPoolExecutor(judge.workers) as ex:
        cands = list(ex.map(generate, ctxs))
    grades = iter(grade_many(judge, [(c["profile"], c["messages"], x["text"]) for c, xs in zip(ctxs, cands) for x in xs]))
    sft, dpo, base_scores = [], [], []
    for c, xs in zip(ctxs, cands):
        for x in xs:
            x["grade"] = next(grades)
            x["score"] = score(c["profile"], x["grade"]) if x["grade"] else None
            if x["origin"] == "base" and x["grade"]:
                base_scores.append(x["score"])
        s, d = select(c, xs, cfg)
        sft += [s] if s else []
        dpo += [d] if d else []
    write_jsonl(f"{a.data}/sft_curated{tag}.jsonl", sft)
    write_jsonl(f"{a.data}/dpo_pairs{tag}.jsonl", dpo)
    print(f"contexts={len(ctxs)} sft={len(sft)} dpo={len(dpo)} untrained mean score={sum(base_scores) / max(1, len(base_scores)):.3f}")
    kept = Counter(x["origin"] for xs in cands for x in xs)
    print(f"complete replies: coached {kept['coached']}/{len(ctxs) * cfg['drafts']}, base {kept['base']}/{len(ctxs) * cfg['base_samples']}")
    print("sft by area", dict(Counter(r["area"] for r in sft)), "origin", dict(Counter(r["origin"] for r in sft)))


if __name__ == "__main__":
    main()
