"""Start vLLM as a subprocess. It lives in its own virtualenv (VLLM_BIN) because its torch and
transformers pins conflict with the training stack."""
import contextlib
import os
import subprocess
import time

import requests


@contextlib.contextmanager
def vllm_server(model, port, gpu_fraction, max_len=16384, adapters=None, extra=()):
    cmd = [os.environ.get("VLLM_BIN", "vllm"), "serve", model, "--port", str(port),
           "--gpu-memory-utilization", str(gpu_fraction), "--max-model-len", str(max_len), *extra]
    if adapters:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(len(adapters)),
                "--lora-modules", *[f"{k}={v}" for k, v in adapters.items()]]
    proc = subprocess.Popen(cmd)
    try:
        deadline = time.time() + 1200
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {proc.returncode}")
            with contextlib.suppress(requests.RequestException):
                if requests.get(f"http://localhost:{port}/health", timeout=2).ok:
                    break
            if time.time() > deadline:
                raise TimeoutError("vLLM did not become healthy in 20 minutes")
            time.sleep(3)
        yield f"http://localhost:{port}/v1"
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
