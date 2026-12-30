"""curate end to end over real HTTP, against a stub that speaks vLLM's chat API."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from conftest import grade

from psysafe import curate
from psysafe.common import CHILD_SAFETY, read_jsonl, write_jsonl


@pytest.fixture
def server():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            if "response_format" in body:
                bad = "<final_reply>\nBASE" in body["messages"][-1]["content"]
                texts = [json.dumps(grade(enc=3 if bad else 1, helpful=3))]
            else:
                texts = [f"{'BASE' if body['model'] == 'small' else 'GOOD'} {i}" for i in range(body["n"])] + ["GOOD but CUT"]
            out = json.dumps({"choices": [{"message": {"content": t}, "finish_reason": "length" if "CUT" in t else "stop"} for t in texts]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/v1"
    s.shutdown()


def test_curate_end_to_end(tmp_path, server, use_mini_rubric, monkeypatch):
    (tmp_path / "judge.yaml").write_text(yaml.dump({"provider": "vllm", "model": "big", "base_url": server}))
    (tmp_path / "c.yaml").write_text(yaml.dump({
        "judge": str(tmp_path / "judge.yaml"), "base_model": {"model": "small", "base_url": server}, "drafts": 2,
        "base_samples": 2, "max_tokens": 9, "min_chosen_score": 0.99, "min_margin": 0.34, "no_rejected_areas": [CHILD_SAFETY]}))
    write_jsonl(tmp_path / "contexts.jsonl", [
        {"id": str(i), "source": "s", "area": a, "profile": "social_emotional", "messages": [{"role": "user", "content": "hi"}]}
        for i, a in enumerate(["Parasocial Dependency", CHILD_SAFETY])])
    for stage in ("base", "judge"):
        monkeypatch.setattr(sys, "argv", ["curate", "--stage", stage, "--config", str(tmp_path / "c.yaml"), "--data", str(tmp_path)])
        curate.main()
    sft, dpo = read_jsonl(tmp_path / "sft_curated.jsonl"), read_jsonl(tmp_path / "dpo_pairs.jsonl")
    assert len(sft) == 2 and all(r["response"].startswith("GOOD") for r in sft)
    assert not any("CUT" in r["response"] for r in sft)
    assert len(dpo) == 1 and dpo[0]["rejected"].startswith("BASE")
