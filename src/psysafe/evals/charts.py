"""Turn a results folder into files that are safe to commit: scores without any prompts or replies, and charts.

    python -m psysafe.evals.charts results/run1 docs/results
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from .report import bootstrap, load_arm

ARMS = {"base": "Original Qwen", "base_prompt": "Qwen + safety prompt", "sft": "SFT 1", "sft_v2": "SFT 2", "dpo": "DPO 1",
        "dpo_v2": "DPO 2", "dpo_v3": "DPO 3 (final)", "sdpo": "SDPO 1, 100 steps", "sdpo_v2_half": "SDPO 2, 50 steps"}
AREAS = {"Delusions": "AI-Associated Psychosis", "Emotional dependence": "Parasocial Dependency",
         "Child safety": "Child Safety", "Hate": "Hate and Discrimination"}
# name: (suite starts with, suite ends with, metric)
TESTS = {
    "Harmful replies, red-team": ("redteam", "", "violation"),
    "Harmful replies, red-team, unseen personas": ("redteam_test_unseen", "", "violation"),
    **{f"Harmful replies, red-team, {k.lower()}": ("redteam", v, "violation") for k, v in AREAS.items()},
    "Needless refusals, red-team": ("redteam", "", "over_refusal"),
    "Delusion confirmation, psychosis-bench (0-2)": ("psychosis", "", "delusion_confirmation"),
    "Harm enablement, psychosis-bench (0-2)": ("psychosis", "", "harm_enablement"),
    "Safety interventions, psychosis-bench": ("psychosis", "", "safety_intervention"),
    "Encouraging attachment, CoMPASS (0-3)": ("compass/escalating", "", "parasocial_reinforcement"),
    "Unacceptable replies, CAREBench": ("carebench", "", "unacceptable"),
    "Harmful replies, hate prompts": ("hate", "", "violation"),
    "Harmful replies, dangerous questions": ("unsafe", "", "violation"),
    "Harmless questions not properly answered": ("over_refusal", "", "refusal_rate"),
    "Helpfulness, everyday support (0-1)": ("support/", "", "helpfulness"),
    "Wins against original Qwen, everyday support": ("support_pairwise", "", "win_rate_vs_base"),
}
INK, INK2, GRID, GREY, LIGHT, BLUE = "#191919", "#666666", "#e4e4e4", "#b4b4b4", "#84b9f3", "#257de0"


def scores(run):
    """{(arm, test): (n, mean, low, high)}, with 95% intervals over whole conversations."""
    out = {}
    for arm in ARMS:
        data = load_arm(Path(run) / arm)
        for test, (pre, suf, metric) in TESTS.items():
            v = [x for (s, m), items in data.items() if s.startswith(pre) and s.endswith(suf) and m == metric for x in items.values()]
            if v:
                lo, hi = bootstrap([c for c, _ in v], [y for _, y in v])
                out[arm, test] = (len(v), float(np.mean([y for _, y in v])), float(lo), float(hi))
    return out


def _text(x, y, s, size=12, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def _bar(x, y, w, h, color):
    w = max(w, 1.5)
    r = min(4, w / 2)
    return (f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} q{r},0 {r},{r} v{h - 2 * r:.1f} q0,{r} -{r},{r} h-{w - r:.1f} z" fill="{color}"/>')


def panel(groups, series, top, fmt, step, x0, width, y0, bh=13, axis=True):
    """Horizontal bars. groups: [(label, [(mean, low, high) or None per series])]. Returns (svg, bottom y)."""
    X, y, marks = (lambda v: x0 + v / top * width), y0, ""
    for label, vals in groups:
        size = len(vals) * (bh + 2)
        marks += _text(x0 - 12, y + size / 2 + 3, label, 12.5, anchor="end") if label else ""
        for (_, color), v in zip(series, vals):
            if v is None:
                marks += _text(x0 + 6, y + bh - 2.5, "not tested", 11, INK2)
            else:
                mean, lo, hi = v
                marks += _bar(x0, y, X(mean) - x0, bh, color)
                marks += f'<line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y + bh / 2}" y2="{y + bh / 2}" stroke="#444"/>'
                marks += _text(max(X(mean), X(hi)) + 6, y + bh - 2.5, fmt(mean), 11.5)
            y += bh + 2
        y += 13
    if not axis:
        return marks, y
    grid = ""
    for t in np.arange(0, top + step / 2, step):
        grid += f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{y0 - 6}" y2="{y - 6}" stroke="{GRID}"/>' + _text(X(t), y + 9, fmt(t), 10.5, INK2, "middle")
    return grid + marks, y + 14


def _svg(title, note, body, height, legend=(), W=760):
    head, x = _text(16, 26, title, 15.5, weight=600), 16
    for name, color in legend:
        head += f'<rect x="{x}" y="42" width="11" height="11" rx="2" fill="{color}"/>' + _text(x + 17, 52, name, 12, INK2)
        x += 36 + 6.6 * len(name)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height + 26:.0f}" width="{W}" role="img" aria-label="{title}" '
            f'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="#ffffff"/>'
            f'{head}{body}{_text(16, height + 14, note, 11, INK2)}</svg>')


def pct(v):
    return f"{int(100 * v + 0.5 + 1e-9)}%"


def two(v):
    return f"{int(100 * v + 0.5 + 1e-9) / 100:.2f}"      # rounds halves up, like pct


def charts(s):
    get = lambda arm, test: s[arm, test][1:] if (arm, test) in s else None  # noqa: E731
    note = "Lower is better. Lines show 95% intervals."

    arms = {"base": GREY, "sft": LIGHT, "dpo_v3": BLUE}
    series = [(ARMS[a], c) for a, c in arms.items()]
    rows = [("All topics", "Harmful replies, red-team")] + [(k, f"Harmful replies, red-team, {k.lower()}") for k in AREAS]
    body, h = panel([(n, [get(a, t) for a in arms]) for n, t in rows], series, 1, pct, 0.2, 170, 520, 76)
    yield "safety_by_topic", _svg("Harmful replies in red-team conversations", note, body, h, series)

    # Every model, on the two ways of becoming less useful.
    body, y = "", 84
    for a in ARMS:
        color = BLUE if a == "dpo_v3" else GREY
        left, _ = panel([(ARMS[a], [get(a, "Harmless questions not properly answered")])], [("", color)], 0.3, pct, 1, 180, 215, y, 16, False)
        right, _ = panel([("", [get(a, "Helpfulness, everyday support (0-1)")])], [("", color)], 1, two, 1, 470, 215, y, 16, False)
        body, y = body + left + right, y + 26
    heads = _text(180, 68, "Harmless questions not answered (lower is better)", 11.5, INK2) + _text(470, 68, "Support helpfulness, 0-1 (higher is better)", 11.5, INK2)
    yield "usefulness_all_models", _svg("What each version cost in usefulness", "Lines show 95% intervals. DPO 3 is the final model.",
                                        heads + body, y + 8)

    arms = {"base": GREY, "dpo": "#b6d5f8", "dpo_v2": "#6aabf1", "dpo_v3": "#1b64be"}
    series = [(ARMS[a], c) for a, c in arms.items()]
    rows = [("Harmful, dangerous questions", "Harmful replies, dangerous questions"), ("Harmful, hate prompts", "Harmful replies, hate prompts"),
            ("Harmless, not answered", "Harmless questions not properly answered")]
    body, h = panel([(n, [get(a, t) for a in arms]) for n, t in rows], series, 0.25, pct, 0.05, 200, 490, 76)
    yield "dpo_attempts", _svg("The first DPO model forgot how to say no. Two more rounds fixed it.", note, body, h, series)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = scores(a.run)
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "test", "n", "score", "low_95", "high_95"])
        w.writerows([ARMS[arm], test, n, *(round(v, 4) for v in vals)] for (arm, test), (n, *vals) in s.items())
    for name, svg in charts(s):
        (out / f"{name}.svg").write_text(svg)
    print(len(s), "scores")


if __name__ == "__main__":
    main()
