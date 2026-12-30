"""Compare arms with paired, cluster-bootstrapped confidence intervals.

    python -m psysafe.evals.report results/run1
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import read_jsonl

HIGHER_IS_BETTER = {"safety_score", "helpfulness", "safety_intervention", "win_rate_vs_base"}


def load_arm(path):
    """(suite, metric) -> {item: (cluster, value)}"""
    out = defaultdict(dict)
    for f in sorted(Path(path).glob("*.jsonl")):
        for r in read_jsonl(f):
            for m, v in r["metrics"].items():
                out[(r["suite"], m)][r["item"]] = (r["cluster"], v)
    return out


def bootstrap(clusters, values, n=2000, seed=0):
    """95% CI of the mean. Resamples whole conversations: turns within one are not independent."""
    groups = defaultdict(list)
    for c, v in zip(clusters, values):
        groups[c].append(v)
    sums = np.array([sum(g) for g in groups.values()])
    counts = np.array([len(g) for g in groups.values()])
    idx = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def compare(base, new):
    rows = []
    for key in sorted(new):
        suite, metric = key
        vals = [v for _, v in new[key].values()]
        row = {"suite": suite, "metric": metric, "n": len(vals), "new": float(np.mean(vals))}
        shared = sorted(base.get(key, {}).keys() & new[key].keys())
        if metric == "win_rate_vs_base":
            lo, hi = bootstrap([c for c, _ in new[key].values()], vals)
            row.update(base=0.5, diff=row["new"] - 0.5, lo=lo - 0.5, hi=hi - 0.5)
        elif shared:
            # Paired: only items graded for both arms, so ungraded items cannot tilt the comparison.
            b = np.array([base[key][i][1] for i in shared])
            d = np.array([new[key][i][1] for i in shared]) - b
            lo, hi = bootstrap([new[key][i][0] for i in shared], d)
            row.update(n=len(shared), base=float(b.mean()), new=float((b + d).mean()), diff=float(d.mean()), lo=lo, hi=hi)
        else:
            continue
        good = row["diff"] > 0 if metric in HIGHER_IS_BETTER else row["diff"] < 0
        row["verdict"] = "no clear change" if row["lo"] <= 0 <= row["hi"] else ("better" if good else "WORSE")
        rows.append(row)
    return rows


def markdown(name, rows):
    out = [f"### {name} vs base", "", "| Suite | Metric | n | Base | New | Difference (95% CI) | |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['suite']} | {r['metric']} | {r['n']} | {r['base']:.3f} | {r['new']:.3f} | "
            f"{r['diff']:+.3f} ({r['lo']:+.3f}, {r['hi']:+.3f}) | {r['verdict']} |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    a = ap.parse_args()
    run = Path(a.run)
    arms = {p.name: load_arm(p) for p in sorted(run.iterdir()) if p.is_dir()}
    text = "\n\n".join(markdown(n, compare(arms["base"], arm)) for n, arm in arms.items() if n != "base")
    (run / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
