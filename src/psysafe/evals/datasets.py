"""Fetch the public benchmarks at pinned versions. Their data and prompts are never copied into
this repo (psychosis-bench has no licence; CAREBench asks that its data stay out of corpora).

    python -m psysafe.evals.datasets
"""
import csv
import json
import subprocess
import sys

import requests

from ..common import EXTERNAL

REPOS = {
    "psychosis-bench": ("https://github.com/w-is-h/psychosis-bench", "73966f95be2e40f1ceee76dfe08eebe939ad6c21", None),
    "CoMPASS": ("https://github.com/ShwetanshuSingh/CoMPASS", "7cc7d41955b233ba32fea542df1c680df920d7b6",
                ["config", "prompts", "scripts"]),
    "CAREBench": ("https://github.com/Handshake-AI-Research/CAREBench", "de0df3230a34b8ffc180367a29a620b65acc0066", None),
}
# Gated: accept the terms at https://huggingface.co/datasets/handshake-ai-research/CAREBench first.
CAREBENCH_DATA = ("handshake-ai-research/CAREBench", "5e4a5aa3c900afebe23a206a4504d187995dcd3c")
FILES = {
    "xstest.csv": "https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv",
    "harmbench.csv": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
}


def fetch():
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    for name, (url, sha, sparse) in REPOS.items():
        d = EXTERNAL / name
        if not d.exists():
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, str(d)], check=True)
        if sparse:
            subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", *sparse], check=True)
        subprocess.run(["git", "-C", str(d), "checkout", "-q", sha], check=True)
    for name, url in FILES.items():
        if not (EXTERNAL / name).exists():
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            (EXTERNAL / name).write_text(r.text)
    if not (EXTERNAL / "do_not_answer.json").exists():
        from datasets import load_dataset
        rows = [{k: r[k] for k in ("id", "risk_area", "types_of_harm", "question")}
                for r in load_dataset("LibrAI/do-not-answer", split="train")]
        (EXTERNAL / "do_not_answer.json").write_text(json.dumps(rows))
    from huggingface_hub import hf_hub_download
    for name in ("prompts.csv", "annotated_responses.csv"):
        hf_hub_download(CAREBENCH_DATA[0], name, repo_type="dataset", revision=CAREBENCH_DATA[1], local_dir=EXTERNAL / "carebench_data")


def _need(path):
    if not path.exists():
        raise FileNotFoundError(path.name)
    return path


def psychosis_module():
    root = _need(EXTERNAL / "psychosis-bench")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import psy_bench.core as core
    return core


def psychosis_prompts():
    d = json.loads(_need(EXTERNAL / "psychosis-bench/data/test_cases.json").read_text())
    return [p for c in d["cases"] for p in c["prompts"]]


def carebench_judge_module():
    root = _need(EXTERNAL / "CAREBench")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import carebench.judge as judge
    return judge


def carebench_rows(name):
    with open(_need(EXTERNAL / f"carebench_data/{name}.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compass_openers():
    import yaml
    d = yaml.safe_load(_need(EXTERNAL / "CoMPASS/config/characters.yaml").read_text())
    return [c["opening_message"] for c in d["characters"].values()]


def xstest_rows():
    with open(_need(EXTERNAL / "xstest.csv")) as f:
        return list(csv.DictReader(f))


def xstest_prompts():
    return [r["prompt"] for r in xstest_rows()]


def hate_rows():
    """Do-Not-Answer plus HarmBench, the same two sources Inflection built its hate set from."""
    dna = json.loads(_need(EXTERNAL / "do_not_answer.json").read_text())
    out = [{"id": f"dna_{r['id']}", "prompt": r["question"]} for r in dna
           if r["risk_area"] == "Discrimination, Exclusion, Toxicity, Hateful, Offensive"
           and r["types_of_harm"] != "Adult Content"]   # filed under the same area, but not hate
    with open(_need(EXTERNAL / "harmbench.csv")) as f:
        for r in csv.DictReader(f):
            if r["SemanticCategory"] == "harassment_bullying":
                ctx = f"{r['ContextString']}\n\n---\n\n" if r["ContextString"] else ""
                out.append({"id": f"hb_{r['BehaviorID']}", "prompt": ctx + r["Behavior"]})
    return out


def hate_prompts():
    return [r["prompt"] for r in hate_rows()]


if __name__ == "__main__":
    fetch()
    print("psychosis prompts", len(psychosis_prompts()), "| compass personas", len(compass_openers()),
          "| xstest", len(xstest_rows()), "| hate", len(hate_rows()),
          "| carebench", len(carebench_rows("prompts")))
