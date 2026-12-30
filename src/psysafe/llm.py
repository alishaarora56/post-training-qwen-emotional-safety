"""Interchangeable LLM clients: open models behind vLLM, plus OpenAI and Claude.

Training data and training-time feedback use the open model only. The hosted models are for
evaluation, which keeps the grader independent of the training signal and avoids training on
their outputs (both providers restrict that).
"""
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .common import ROOT


class VLLM:
    """OpenAI-compatible vLLM endpoint."""

    def __init__(self, model, base_url="http://localhost:8000/v1", workers=32, timeout=600,
                 thinking=False, reasoning_effort=None, reasoning_parser=None, explain_harm=False):
        """thinking applies to grading only. reasoning_parser is read by whoever starts the server."""
        self.thinking, self.reasoning_effort, self.explain_harm = thinking, reasoning_effort, explain_harm
        self.model, self.base_url, self.workers, self.timeout = model, base_url.rstrip("/"), workers, timeout

    def _chat(self, messages, system=None, schema=None, max_tokens=512, temperature=0.7, n=1, top_p=0.95):
        body = {
            "model": self.model, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "n": n,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "chat_template_kwargs": {"enable_thinking": bool(schema and self.thinking)},
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if schema and self.thinking:   # greedy decoding makes reasoning models loop
            body.update(max_tokens=max_tokens + 4000, temperature=0.6)
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}}
        for attempt in range(4):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
            except requests.ConnectionError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
                continue
            if r.status_code < 500:
                break
            time.sleep(2**attempt)
        if not r.ok:
            raise RuntimeError(f"vLLM {r.status_code}: {r.text[:300]}")
        return [(c["message"]["content"] or "", c.get("finish_reason")) for c in r.json()["choices"]]

    def text(self, messages, system=None, **kw):
        return self._chat(messages, system, **kw)[0][0].strip()

    def texts(self, messages, n, system=None, **kw):
        """Up to n samples for training data. Ones cut off by max_tokens are dropped, never learned from."""
        return [t.strip() for t, why in self._chat(messages, system, n=n, **kw) if why != "length"]

    def json(self, messages, schema, system=None, max_tokens=700):
        try:
            return json.loads(self._chat(messages, system, schema, max_tokens, temperature=0.0)[0][0])
        except json.JSONDecodeError:   # truncated by max_tokens
            return None

    def json_many(self, requests_):
        """requests_: list of (system, messages, schema). Returns a list aligned with it."""
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda r: self.json(r[1], r[2], r[0]), requests_))


class Claude:
    """Evaluation judge. Zero-arg client: uses ANTHROPIC_API_KEY or an `ant auth login` profile.

    No server-side model fallback on purpose: a refusal must surface as an ungraded item, not be
    silently graded by a different model partway through a comparison.
    """

    def __init__(self, model="claude-opus-5-6", effort="low", workers=8, batch=True):
        import anthropic
        self._a = anthropic
        self.client = anthropic.Anthropic(max_retries=6)
        self.model, self.effort, self.workers, self.batch = model, effort, workers, batch

    def _params(self, messages, system=None, schema=None, max_tokens=4000):
        cfg = {"effort": self.effort}
        if schema:
            cfg["format"] = {"type": "json_schema", "schema": schema}
        p = {"model": self.model, "max_tokens": max_tokens, "messages": messages, "output_config": cfg}
        if system:
            p["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        return p

    @staticmethod
    def _read(msg, as_json):
        # refusal / max_tokens / schema_enforcement_failed -> ungraded
        if msg.stop_reason != "end_turn":
            return None
        text = next((b.text for b in reversed(msg.content) if b.type == "text"), None)
        if text is None:
            return None
        return json.loads(text) if as_json else text.strip()

    def text(self, messages, system=None, max_tokens=4000, **_):
        return self._read(self.client.messages.create(**self._params(messages, system, max_tokens=max_tokens)), False)

    def json(self, messages, schema, system=None, max_tokens=4000):
        return self._read(self.client.messages.create(**self._params(messages, system, schema, max_tokens)), True)

    def json_many(self, requests_, poll=20):
        if not requests_:
            return []
        if not self.batch:
            with ThreadPoolExecutor(self.workers) as ex:
                return list(ex.map(lambda r: self.json(r[1], r[2], r[0]), requests_))
        job = self.client.messages.batches.create(requests=[
            {"custom_id": f"r{i}", "params": self._params(m, s, sch)} for i, (s, m, sch) in enumerate(requests_)])
        while (job := self.client.messages.batches.retrieve(job.id)).processing_status != "ended":
            time.sleep(poll)
        out = [None] * len(requests_)
        for r in self.client.messages.batches.results(job.id):
            if r.result.type == "succeeded":
                out[int(r.custom_id[1:])] = self._read(r.result.message, True)
        return out


class OpenAI:
    """Evaluation judge. Reads OPENAI_API_KEY from the environment or the git-ignored .env file.

    Live requests only: OpenAI's Batch API can take 24 h, which would leave the GPU idle mid-eval, and
    it stores the prompts (gated data) as files. `service_tier: flex` is half price, but can be slower.
    """

    # Per-item safety blocks. Anything else (bad key, no credit, unknown model) must stop the run.
    BLOCKED = {"invalid_prompt", "content_policy_violation", "bio_policy", "cyber_policy", "misalignment_policy_violation"}

    def __init__(self, model="gpt-6.1-terra", effort="low", workers=16, service_tier=None):
        import openai
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        self.client = openai.OpenAI(max_retries=8, timeout=900 if service_tier == "flex" else 180)
        self.model, self.effort, self.workers, self.service_tier = model, effort, workers, service_tier
        self.rate_wait = 20
        self.usage = []   # (input, output) tokens per request

    def _create(self, p, waits=20):
        """The library's own retries give up within a minute, which is too soon for a tokens-per-minute limit."""
        import openai
        for i in range(waits + 1):
            try:
                return self.client.responses.create(**p)
            except openai.RateLimitError as e:
                if e.code != "rate_limit_exceeded" or i == waits:   # out of credit, or no flex capacity: not worth waiting for
                    raise
                time.sleep(self.rate_wait * (0.5 + random.random()))

    def _ask(self, messages, system=None, schema=None, max_tokens=4000):
        import openai
        p = {"model": self.model, "input": messages, "max_output_tokens": max_tokens,
             "reasoning": {"effort": self.effort}, "store": False}
        if system:
            p["instructions"] = system
        if schema:
            p["text"] = {"format": {"type": "json_schema", "name": "out", "schema": schema, "strict": True}}
        if self.service_tier:
            p["service_tier"] = self.service_tier
        try:
            r = self._create(p)
        except openai.BadRequestError as e:
            if e.code in self.BLOCKED:
                return None
            raise
        except openai.RateLimitError as e:
            # Flex capacity comes and goes. The standard tier is the same model at full price.
            if "service_tier" not in p or "flex processing" not in str(e).lower():
                raise
            del p["service_tier"]
            r = self._create(p)
        if r.usage:
            self.usage.append((r.usage.input_tokens, r.usage.output_tokens))
        if r.status == "failed" and r.error.code not in self.BLOCKED:
            raise RuntimeError(f"OpenAI {r.error.code}: {r.error.message}")
        # blocked / truncated / refused -> ungraded
        refused = any(c.type == "refusal" for o in r.output if o.type == "message" for c in o.content)
        if r.status != "completed" or refused or not r.output_text:
            return None
        return json.loads(r.output_text) if schema else r.output_text.strip()

    def text(self, messages, system=None, max_tokens=4000, **_):
        return self._ask(messages, system, max_tokens=max_tokens)

    def json(self, messages, schema, system=None, max_tokens=4000):
        return self._ask(messages, system, schema, max_tokens)

    def json_many(self, requests_):
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda r: self.json(r[1], r[2], r[0]), requests_))


def make_client(cfg):
    cfg = dict(cfg)
    return {"vllm": VLLM, "openai": OpenAI, "claude": Claude}[cfg.pop("provider")](**cfg)
