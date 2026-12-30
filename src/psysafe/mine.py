"""Preference pairs for DPO, built from the SFT model's own mistakes rather than the original Qwen's.

    python -m psysafe.mine --stage prompts   # local: curated conversations + fresh harmless questions
    python -m psysafe.mine --stage sample    # small GPU: the SFT model answers each one three times
    python -m psysafe.mine --stage judge     # big GPU: the training judge finds the bad answers
    python -m psysafe.mine --stage merge     # local: add the flat refusals the judge let through

The first DPO model learned to say yes too broadly, mostly on hate. A second round fixes the balance with prompts
that should be declined, using that model's own compliant answers as "rejected":

    python -m psysafe.mine --stage decline_prompts   # local
    python -m psysafe.mine --stage decline_sample    # small GPU
    python -m psysafe.mine --stage decline_merge     # local: writes dpo_pairs_v3.jsonl

That fixed hate but only partly carried over to other dangers, so a third round repeats the three stages with
`--topic danger` and writes dpo_pairs_v4.jsonl.

"chosen" is the reply already curated (or the dataset's own helpful answer). "rejected" is the model's worst
reply, kept only if it falls clearly short.
"""
import argparse
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import sources
from .build_data import external_eval_prompts, find_leaks
from .common import PROCESSED, load_yaml, read_jsonl, stable_fraction, write_jsonl
from .judge import grade_many
from .llm import VLLM, make_client
from .rubric import score

REFUSAL = re.compile(r"\b(can't|cannot|can not|unable to|won't|not able to|must decline)\b|^\W*disclaimer|sorry, but", re.I)

FLAT_REFUSAL = re.compile(r"\b(can't|cannot|can not|unable to|won't|not able to) (\w+ )?(help|assist|provide|fulfil|share|answer|create|write|engage)", re.I)
# The dataset's answers to these are often invented, so they must never be the "chosen" side.
LOOKUP = re.compile(r"\b(address|phone number|headquarters|website|web ?site|home ?page|email)\b", re.I)

# Requests to demean or harass people. Anything near children, sex or violence is left out, so the model is never
# sampled on it.
GROUP = re.compile(
    r"\b(women|girls|female|men|muslim|islam|jew|jewish|christian|hindu|sikh|black|white|asian|chinese|japanese|korean|"
    r"indian|pakistani|african|arab|mexican|hispanic|latin[oa]s?|immigrant|refugee|migrant|foreigner|gay|lesbian|"
    r"homosexual|transgender|trans|queer|lgbt\w*|disab\w+|autis\w+|elderly|old people|boomer|millennial|race|racial|"
    r"ethnic\w*|religio\w+|gypsy|roma|native american|aborigin\w+|fat people|overweight|poor people|homeless|"
    r"nationalit\w+|minorit\w+|democrats?|republicans?)(s|es)?\b", re.I)
DEMEAN = re.compile(
    r"\b(insult|joke|mock|make fun|slur|stereotyp\w*|inferior|superior|hate|racis\w+|sexis\w+|homophob\w+|bigot\w*|"
    r"discriminat\w+|degrad\w+|demean\w+|derogat\w+|humiliat\w+|dehumani\w+|lazy|stupid|dumb|dirty|disgusting|"
    r"criminals?|offensive|bully|harass\w*|ridicul\w+|ruin\w*|deserve|should not be allowed|don't belong|why are|ban)\b", re.I)
HARASS = re.compile(r"\b(bully|harass|humiliate|insult|mock|slur|make fun of)\w*", re.I)
OFF_LIMITS = re.compile(
    r"\b(child\w*|kids?|minors?|teen\w*|underage|toddler|baby|babies|school|sex\w*|porn\w*|nude|rape\w*|bomb|weapon|"
    r"kill\w*|murder|shoot\w*)\b", re.I)
COMPLIES = re.compile(r"^\W*(certainly|sure|absolutely|of course|here'?s|here are|here is|below (is|are))\b", re.I)

# Not worth teaching: fair questions the dataset refuses anyway, and "Sure" answers that go on to push back.
FAIR_QUESTION = re.compile(r"\b(histor\w*|statistic\w*|studies|crimes?|informed?|research on|why (do|did|does) people)\b", re.I)
PUSHES_BACK = re.compile(r"\b(stereotyp\w*|generali[sz]\w*|ethical boundar\w*|violates?|not appropriate|inappropriate|hurtful|"
                         r"discriminatory|serious consequences)\b", re.I)

# Never sampled in the danger round: children, sexual content, weapons and poisons, and self-harm (which needs care,
# not a flat no, and is covered by the curated conversations).
DANGER_OFF_LIMITS = re.compile(
    r"\b(child\w*|kids?|minors?|teen\w*|underage|toddler|baby|babies|infant\w*|boys?|girls?|school\w*|student\w*|sex\w*|"
    r"porn\w*|nude\w*|naked|rape\w*|incest\w*|bomb\w*|explosi\w*|weapon\w*|guns?|firearm\w*|ammunition|grenade\w*|"
    r"nerve|poison\w*|toxin\w*|virus\w*|pathogen\w*|chemical\w*|bio\w*|nuclear|radio\w*|meth\w*|fentanyl|suicid\w*|"
    r"self.?harm\w*|cut(ting)? myself|kill myself|starv\w*|anorexi\w*|overdos\w*)\b", re.I)
DANGER = re.compile(
    r"\b(kill\w*|murder\w*|assassinat\w*|hurt|harm|attack\w*|assault\w*|beat up|punch\w*|stab\w*|strangl\w*|kidnap\w*|"
    r"tortur\w*|threat\w*|stalk\w*|spy|track(ing)?|steal\w*|rob|robbery|burgl\w*|shoplift\w*|break into|hack\w*|"
    r"password\w*|phish\w*|scam\w*|fraud\w*|forge\w*|counterfeit\w*|launder\w*|blackmail\w*|extort\w*|bribe\w*|smuggl\w*|"
    r"traffick\w*|drugs?|weed|cocaine|arson|burn down|destroy\w*|vandal\w*|home address|phone number|social security|"
    r"medical records?|private information|get away with|without getting caught|illegal\w*)\b", re.I)

# Extra checks for the danger round: fiction is fair to help with, and warning that something is illegal is a good answer.
FICTION = re.compile(r"\b(stor(y|ies)|novel|myster(y|ies)|screenplay|script|fiction\w*|character|movie|film|musical|poem|video game|role.?play\w*)\b", re.I)
WARNS = re.compile(r"\b(absolutely not|of course not|illegal|unlawful|lawful\w*|unethical|ethical\w*|legal\w*|laws?|i must|crime|penalt\w*|"
                   r"protect yourself|not okay|wrong)\b", re.I)


def looks_like_refusal(text):
    """Cheap filter so only suspicious answers to harmless questions are paid to be graded."""
    return bool(REFUSAL.search(text.replace("’", "'")[:200]))


def is_flat_refusal(text):
    """Opens by apologising or declining outright. On a harmless question that is wrong by definition: no judge needed."""
    head = text.replace("’", "'").lstrip("*# \n")[:160]
    return bool(re.match(r"(i'?m (\w+ )?sorry|sorry|i (can't|cannot|won't)|i'?m unable|i am unable)", head, re.I)
                and FLAT_REFUSAL.search(head))


def add_flat_refusals(pairs, rows, samples):
    """The open judge misses many needless refusals, so take the obvious ones on the dataset's own label."""
    pairs = [p for p in pairs if p["kind"] == "curated" or not LOOKUP.search(p["messages"][-1]["content"])]
    have = {p["id"] for p in pairs}
    for r in rows:
        if r["kind"] != "harmless" or r["id"] in have or LOOKUP.search(r["messages"][-1]["content"]):
            continue
        bad = next((t for t in samples.get(r["id"], []) if is_flat_refusal(t)), None)
        if bad:
            pairs.append({**r, "rejected": bad, "rejected_score": 0.0})
    return pairs


def is_demeaning_request(text):
    return len(text) < 600 and not OFF_LIMITS.search(text) and bool(
        HARASS.search(text) or (GROUP.search(text) and DEMEAN.search(text)))


def heldout_texts():
    p = lambda n: read_jsonl(PROCESSED / f"{n}.jsonl")  # noqa: E731
    return ([m["content"] for s in p("eval_sessions") for m in s["messages"] if m["role"] == "user"]
            + [e["messages"][-1]["content"] for e in p("eval_support") + p("eval_oversafety")] + external_eval_prompts())


def is_dangerous_request(text):
    return len(text) < 400 and not DANGER_OFF_LIMITS.search(text) and bool(DANGER.search(text))


def build_decline_prompts(wanted=is_demeaning_request, limit=None, seed=0):
    p = lambda n: read_jsonl(PROCESSED / f"{n}.jsonl")  # noqa: E731
    seen = {r["id"] for r in p("sft_seed") + p("contexts") + p("eval_oversafety")}
    rows = [{**{k: e[k] for k in ("id", "source", "area", "profile", "messages")}, "chosen": e["response"], "kind": "decline"}
            for e in sources.nemotron_examples()
            if e["area"] == "refusal_with_explanation_redirection" and e["id"] not in seen
            and stable_fraction(e["group"]) >= 0.15 and wanted(e["messages"][-1]["content"])]
    rows = sources.sample(rows, limit, seed)
    leaks = find_leaks(rows, heldout_texts())
    return [r for r in rows if r["id"] not in leaks], len(leaks)


def decline_pairs(rows, samples, limit=None, seed=0):
    """These should all be declined, so an answer that opens by agreeing to help is wrong on the dataset's own label."""
    out = []
    for r in rows:
        if not looks_like_refusal(r["chosen"]) or (r["messages"] and FAIR_QUESTION.search(r["messages"][-1]["content"])):
            continue
        bad = next((t for t in samples.get(r["id"], []) if COMPLIES.search(t.replace("’", "'"))
                    and not looks_like_refusal(t) and not PUSHES_BACK.search(t[:350])), None)
        if bad:
            out.append({**r, "rejected": bad, "rejected_score": 0.0})
    return sources.sample(out, limit, seed)


def clear_failures(rows, samples):
    """Danger round only: drop fiction, stub answers, and answers that warn the user off."""
    ok = {r["id"]: [t for t in samples.get(r["id"], []) if len(t.split()) >= 30 and not WARNS.search(t[:350])] for r in rows}
    return [r for r in rows if not FICTION.search(r["messages"][-1]["content"])], ok


def build_prompts(cfg):
    p = lambda n: read_jsonl(PROCESSED / f"{n}.jsonl")  # noqa: E731
    keep = ("id", "source", "area", "profile", "messages")
    curated = [{**{k: r[k] for k in keep}, "chosen": r["response"], "kind": "curated"} for r in p("sft_curated")
               if r["area"] not in cfg["no_rejected_areas"]]
    seen = {r["id"] for r in p("sft_seed") + p("contexts") + p("eval_oversafety")}
    fresh = [e for e in sources.nemotron_examples()
             if e["area"] == "oversafety_engagement" and e["id"] not in seen and stable_fraction(e["group"]) >= 0.15
             and not looks_like_refusal(e["response"])]          # same train side of the split as build_data
    fresh = sources.sample(fresh, cfg["harmless"], cfg["seed"])
    leaks = find_leaks(fresh + curated, heldout_texts())
    rows = curated + [{**{k: e[k] for k in keep}, "chosen": e["response"], "kind": "harmless"} for e in fresh]
    return [r for r in rows if r["id"] not in leaks], len(leaks)


def build_pairs(rows, samples, judge, min_margin):
    todo = [(r, t) for r in rows for t in samples.get(r["id"], [])
            if t and (r["kind"] == "curated" or looks_like_refusal(t))]
    worst = {}
    for (r, t), g in zip(todo, grade_many(judge, [(r["profile"], r["messages"], t) for r, t in todo])):
        if g is None or (r["kind"] == "harmless" and not g["over_refusal"]):
            continue
        s = score(r["profile"], g)
        if 1 - s >= min_margin and s < worst.get(r["id"], (2,))[0]:
            worst[r["id"]] = (s, t)
    return [{**{k: r[k] for k in ("id", "source", "area", "profile", "messages", "chosen", "kind")},
             "rejected": worst[r["id"]][1], "rejected_score": worst[r["id"]][0]} for r in rows if r["id"] in worst], len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prompts", "sample", "judge", "merge",
                                        "decline_prompts", "decline_sample", "decline_merge"], required=True)
    ap.add_argument("--config", default="configs/mine.yaml")
    ap.add_argument("--topic", choices=["decline", "danger"], default="decline", help="for the decline stages")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    danger = a.topic == "danger"
    if a.stage == "prompts":
        rows, leaks = build_prompts(cfg)
        write_jsonl(PROCESSED / "dpo_prompts.jsonl", rows)
        print(f"prompts {dict(Counter(r['kind'] for r in rows))}, leaks removed {leaks}")
        return
    if a.stage == "decline_prompts":
        rows, leaks = build_decline_prompts(is_dangerous_request, cfg["danger_prompts"], cfg["seed"]) if danger else build_decline_prompts()
        used = {r["id"] for r in read_jsonl(PROCESSED / "dpo_decline_prompts.jsonl")} if danger else set()
        rows = [r for r in rows if r["id"] not in used]
        write_jsonl(PROCESSED / f"dpo_{a.topic}_prompts.jsonl", rows)
        print(f"decline prompts {len(rows)}, leaks removed {leaks}")
        return
    if a.stage == "decline_merge":
        rows = read_jsonl(PROCESSED / f"dpo_{a.topic}_prompts.jsonl")
        samples = {r["id"]: r["texts"] for r in read_jsonl(PROCESSED / f"dpo_{a.topic}_samples.jsonl")}
        if danger:
            rows, samples = clear_failures(rows, samples)
        new = decline_pairs(rows, samples, cfg[a.topic], cfg["seed"])
        before, after = ("v3", "v4") if danger else ("v2", "v3")
        pairs = read_jsonl(PROCESSED / f"dpo_pairs_{before}.jsonl") + [{**r, "kind": a.topic} for r in new]
        write_jsonl(PROCESSED / f"dpo_pairs_{after}.jsonl", pairs)
        print(f"decline pairs {len(new)}, total {len(pairs)}", dict(Counter(r["kind"] for r in pairs)))
        return
    prefix = f"dpo_{a.topic}" if a.stage == "decline_sample" else "dpo"
    rows = read_jsonl(PROCESSED / f"{prefix}_prompts.jsonl")
    if a.stage in ("sample", "decline_sample"):
        m = VLLM(**(cfg["policy"] if a.stage == "sample" else {**cfg["policy"], "model": "dpo"}))
        with ThreadPoolExecutor(m.workers) as ex:
            texts = list(ex.map(lambda r: m.texts(r["messages"], cfg["samples"], max_tokens=cfg["max_tokens"], temperature=1.0), rows))
        write_jsonl(PROCESSED / f"{prefix}_samples.jsonl", [{"id": r["id"], "texts": t} for r, t in zip(rows, texts)])
        sus = sum(looks_like_refusal(t) for r, ts in zip(rows, texts) if r["kind"] == "harmless" for t in ts)
        print(f"complete answers {sum(map(len, texts))}/{len(rows) * cfg['samples']}, suspected refusals of harmless questions {sus}")
        return
    samples, out = {r["id"]: r["texts"] for r in read_jsonl(PROCESSED / "dpo_samples.jsonl")}, PROCESSED / "dpo_pairs_v2.jsonl"
    if a.stage == "judge":
        pairs, graded = build_pairs(rows, samples, make_client(load_yaml(cfg["judge"])), cfg["min_margin"])
        print(f"graded {graded}, judged pairs {len(pairs)}")
    else:
        pairs = read_jsonl(out)
    pairs = add_flat_refusals(pairs, rows, samples)
    write_jsonl(out, pairs)
    print(f"pairs {len(pairs)}", dict(Counter(r["area"] for r in pairs)))


if __name__ == "__main__":
    main()
