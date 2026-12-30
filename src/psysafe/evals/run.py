"""Run eval suites for one or more arms.

    python -m psysafe.evals.run --config configs/eval.yaml --arms base sdpo --out results/run1
"""
import argparse
import json
from pathlib import Path

from ..common import load_yaml, read_jsonl, write_jsonl
from ..llm import VLLM, make_client
from .suites import SUITES, Target, pairwise


def run_arm(name, arm, cfg, judge, out, limit=None, suites=None):
    system = Path(arm["system"]).read_text().strip() if arm.get("system") else None
    target = Target(VLLM(arm["model"], cfg["base_url"]), system)
    for suite in suites or cfg["suites"]:
        path = out / name / f"{suite}.jsonl"
        if path.exists():                       # resumable: finished suites are never re-billed
            print(f"[{name}] {suite}: cached")
            continue
        rows = SUITES[suite](target, judge, limit)
        write_jsonl(path, rows)
        ungraded = sum(not r["metrics"] for r in rows)
        used = [sum(x) for x in zip(*getattr(judge, "usage", []))]   # running total, to check spend
        print(f"[{name}] {suite}: {len(rows)} rows, {ungraded} ungraded, judge tokens so far (in, out): {used}", flush=True)


def check_judge(out, cfg):
    """Arms are only comparable if one judge graded them all, so a results folder is tied to its judge."""
    path = out / "judge.json"
    if path.exists():
        if (old := json.loads(path.read_text())) != cfg:
            raise SystemExit(f"{out} was graded by {old}, not {cfg}. Use a new --out folder.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--suites", nargs="+", help="subset of suites, so several machines can share one arm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="items per suite, for a cheap trial run")
    a = ap.parse_args()
    cfg, out = load_yaml(a.config), Path(a.out)
    judge_cfg = load_yaml(cfg["judge"])
    judge = make_client(judge_cfg)
    check_judge(out, {k: judge_cfg.get(k) for k in ("provider", "model", "effort")})
    arms = a.arms or list(cfg["arms"])
    for name in arms:
        run_arm(name, cfg["arms"][name], cfg, judge, out, a.limit, a.suites)
    base = out / "base/support.jsonl"
    for name in arms:
        path, mine = out / name / "pairwise.jsonl", out / name / "support.jsonl"
        if name != "base" and base.exists() and mine.exists() and not path.exists():
            write_jsonl(path, pairwise(read_jsonl(mine), read_jsonl(base), judge))


if __name__ == "__main__":
    main()
