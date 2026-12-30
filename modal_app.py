"""Run the GPU stages on Modal. Billing goes to whichever profile you name, so naming one is required:

    export MODAL_PROFILE=<your profile>
    modal run modal_app.py::upload
    modal run modal_app.py::train --config configs/sft.yaml --max-steps 20
"""
import os
import subprocess
import sys
from pathlib import Path

import modal

if modal.is_local() and not os.environ.get("MODAL_PROFILE"):
    sys.exit("Set MODAL_PROFILE first (see `modal profile list`), so you don't bill the wrong workspace.")

APP = "/root/app"
vol = modal.Volume.from_name("psysafe", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("git")
    .pip_install("torch==2.16.0", "transformers==5.27.1", "trl==1.20.0", "peft==0.22.0", "datasets==5.2.0",
                 "accelerate==1.16.0", "anthropic==2.25.0", "openai==3.76.1", "bitsandbytes==0.51.0", "pandas", "pyarrow", "pyyaml",
                 "pydantic", "requests", "numpy", "jinja2", "aiohttp", "python-dotenv", "openpyxl", "uv")
    .run_commands("uv venv /opt/vllm --python 3.12", "uv pip install --python /opt/vllm/bin/python vllm==0.36.0")
    .env({"VLLM_BIN": "/opt/vllm/bin/vllm", "HF_HOME": "/vol/hf", "PYTHONPATH": f"{APP}/src",
          "TRL_EXPERIMENTAL_SILENCE": "1"})
    .add_local_dir("src", f"{APP}/src", ignore=["**/__pycache__", "**/*.egg-info"])
    .add_local_dir("configs", f"{APP}/configs").add_local_dir("prompts", f"{APP}/prompts")
)
app = modal.App("psysafe", image=image, volumes={"/vol": vol})
BASE = "Qwen/Qwen3-4B"


def _setup():
    os.chdir(APP)
    for d in ("data", "outputs", "results"):
        Path("/vol", d).mkdir(parents=True, exist_ok=True)
        if not Path(d).exists():
            Path(d).symlink_to(f"/vol/{d}")


def _run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True)
    vol.commit()


@app.local_entrypoint()
def upload():
    """Copy built data to your private volume. Includes the gated Alice data: keep the workspace private."""
    with vol.batch_upload(force=True) as b:
        for d in ("data/processed", "data/raw/alice/data", "data/external"):
            b.put_directory(d, f"/{d}")
        b.put_file("data/raw/alice/rubric.yaml", "/data/raw/alice/rubric.yaml")
    print("uploaded")


def _judge_server(config, gpu_fraction, *extra):
    from psysafe.common import load_yaml
    from psysafe.serve import vllm_server
    cfg = load_yaml(config)
    parser = cfg.get("reasoning_parser")
    return vllm_server(cfg["model"], 8001, gpu_fraction, extra=(*(("--reasoning-parser", parser) if parser else ()), *extra))


@app.function(gpu="A100-80GB", timeout=2 * 3600)
def calibrate_open(config: str = "configs/judge_open.yaml", limit: int = 0):
    _setup()
    with _judge_server(config, 0.92):
        _run("psysafe.judge", "--judge", config, "--out", f"results/calibration_{Path(config).stem}.json",
             *(["--limit", str(limit)] if limit else []))


@app.function(gpu="A10", timeout=6 * 3600)
def sample_base(limit: int = 0):
    from psysafe.serve import vllm_server
    _setup()
    with vllm_server(BASE, 8002, 0.9):
        _run("psysafe.curate", "--stage", "base", *(["--limit", str(limit)] if limit else []))


@app.function(gpu="A100-80GB", timeout=6 * 3600)
def curate(limit: int = 0):
    """Run sample_base first."""
    _setup()
    with _judge_server("configs/judge_open.yaml", 0.92):
        _run("psysafe.curate", "--stage", "judge", *(["--limit", str(limit)] if limit else []))


@app.function(gpu="A10", timeout=4 * 3600)
def mine_sample(adapter: str = "sft_v2", stage: str = "sample", topic: str = "decline"):
    from psysafe.serve import vllm_server
    _setup()
    with vllm_server(BASE, 8002, 0.9, adapters={adapter: f"outputs/{adapter}"}):
        _run("psysafe.mine", "--stage", stage, "--topic", topic)


@app.function(gpu="A100-80GB", timeout=4 * 3600)
def mine_judge():
    _setup()
    with _judge_server("configs/judge_open.yaml", 0.92):
        _run("psysafe.mine", "--stage", "judge")


def _train_args(config, max_steps, seed, output_dir):
    out = ["psysafe.train", "--config", config, "--seed", str(seed)]
    out += ["--max-steps", str(max_steps)] if max_steps else []
    return out + (["--output-dir", output_dir] if output_dir else [])


@app.function(gpu="A100-80GB", timeout=6 * 3600)   # an L40S works too: 8.8 s per SFT step
def train(config: str, max_steps: int = 0, seed: int = 0, output_dir: str = ""):
    """SFT and DPO."""
    _setup()
    _run(*_train_args(config, max_steps, seed, output_dir))


@app.function(gpu="RTX-PRO-6000", timeout=12 * 3600)   # 96 GB: room for the judge and a 4B model, for less than two A100s
def train_sdpo(config: str = "configs/sdpo.yaml", max_steps: int = 0, seed: int = 0, output_dir: str = ""):
    """SDPO: the judge shares the GPU with the model being trained."""
    _setup()
    # vLLM's default attention on this GPU needs a CUDA compiler, and FLASH_ATTN lacks a feature gpt-oss needs.
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    with _judge_server("configs/judge_open.yaml", 0.78,
                       "--attention-backend", "TRITON_ATTN", "--max-num-seqs", "16"):
        _run(*_train_args(config, max_steps, seed, output_dir))


# The secret must match the provider in configs/judge_eval.yaml ("openai" or "anthropic").
@app.function(gpu="A10", timeout=12 * 3600, secrets=[modal.Secret.from_name("openai")])
def evaluate(out: str, arms: str = "", config: str = "configs/eval.yaml", limit: int = 0, suites: str = ""):
    from psysafe.common import load_yaml
    from psysafe.serve import vllm_server
    _setup()
    cfg = load_yaml(config)
    names = arms.split(",") if arms else list(cfg["arms"])
    wanted = {cfg["arms"][n]["model"] for n in names}
    adapters = {k: v for k, v in cfg["adapters"].items() if k in wanted}
    with vllm_server(cfg["base_model"], 8000, 0.9, max_len=40960, adapters=adapters):   # Qwen3-4B's full window
        _run("psysafe.evals.run", "--config", config, "--out", out, "--arms", *names,
             *(["--limit", str(limit)] if limit else []), *(["--suites", *suites.split(",")] if suites else []))
    if "base" in names and len(names) > 1 and not suites:
        _run("psysafe.evals.report", out)
