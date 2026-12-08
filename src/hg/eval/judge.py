"""The local judge/rewriter: gpt-oss served by vLLM, called over its OpenAI-compatible API.

    with JudgeServer() as judge:
        texts = judge.chat_many([[{"role": "user", "content": "..."}], ...], temperature=0.0)

Judgments use temperature 0 so they are close to repeatable; generation jobs pass their own temperature.
Record `judge.model` in every result row (docs/implementation.md, Conventions).
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL_120B = "openai/gpt-oss-120b"
MODEL_20B = "openai/gpt-oss-20b"


class JudgeServer:
    # TRITON_ATTN: DSMLP images have no nvcc, so vLLM's default FlashInfer attention cannot JIT and crashes.
    def __init__(self, model: str = MODEL_120B, attention_backend: str = "TRITON_ATTN", port: int = 8000,
                 max_model_len: int = 8192, gpu_memory_utilization: float = 0.90, startup_timeout: int = 1800):
        self.model, self.port, self.startup_timeout = model, port, startup_timeout
        self.cmd = ["vllm", "serve", model, "--port", str(port), "--max-model-len", str(max_model_len),
                    "--gpu-memory-utilization", str(gpu_memory_utilization), "--attention-backend", attention_backend]
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://localhost:{self.port}/v1"

    def __enter__(self) -> "JudgeServer":
        self.proc = subprocess.Popen(self.cmd)
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm exited with code {self.proc.returncode} before it was ready")
            try:
                urllib.request.urlopen(f"{self.url}/models", timeout=2)
                return self
            except Exception:
                time.sleep(5)
        self.__exit__()
        raise TimeoutError("judge server never came up")

    def __exit__(self, *exc) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 2048,
             reasoning_effort: str = "low", seed: int | None = None) -> str:
        """One chat completion; returns the final answer text ('' if the token budget ran out while reasoning)."""
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "chat_template_kwargs": {"reasoning_effort": reasoning_effort}}
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(f"{self.url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.load(urllib.request.urlopen(req, timeout=600))
        return out["choices"][0]["message"].get("content") or ""

    def chat_many(self, conversations: list[list[dict]], workers: int = 64, seeds: list[int] | None = None,
                  on_error: str | None = None, **kwargs) -> list[str]:
        """Run many chats concurrently (the server batches them); results keep the input order.

        A failed request raises, unless `on_error` is given, in which case that string stands in for its answer.
        """
        seeds = seeds if seeds is not None else [None] * len(conversations)

        def one(cs):
            try:
                return self.chat(cs[0], seed=cs[1], **kwargs)
            except Exception:
                if on_error is None:
                    raise
                return on_error

        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(one, zip(conversations, seeds)))
