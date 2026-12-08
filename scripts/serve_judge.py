"""Step 0.1: download the local judge/rewriter and serve it with vLLM (OpenAI-compatible API).

Picks gpt-oss-120b on >= 75 GB GPUs, gpt-oss-20b otherwise (>= 24 GB). Override with --model.
Weights go to the local HF cache (set HF_HOME to Colab local disk, not Drive).

    uv run python scripts/serve_judge.py            # downloads, then serves on :8000
    uv run python scripts/serve_judge.py --check    # also sends one request and exits
"""

import argparse
import subprocess
import sys
import time
import urllib.request
import json

import torch
from huggingface_hub import snapshot_download

PORT = 8000


def pick_model():
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if gb >= 75:
        return "openai/gpt-oss-120b"
    if gb >= 24:
        return "openai/gpt-oss-20b"
    sys.exit(f"GPU has {gb:.0f} GB; too small for a local judge")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--attention-backend", help="e.g. TRITON_ATTN where FlashInfer can't JIT (no nvcc, as on DSMLP)")
    args = ap.parse_args()
    model = args.model or pick_model()

    print(f"downloading {model} ...", flush=True)
    snapshot_download(model)

    cmd = ["vllm", "serve", model, "--port", str(PORT), "--max-model-len", "8192",
           "--gpu-memory-utilization", "0.90"]
    if args.attention_backend:
        cmd += ["--attention-backend", args.attention_backend]
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    if not args.check:
        proc.wait()
        return

    try:
        for _ in range(180):  # up to ~15 min for load
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=2)
                break
            except Exception:
                time.sleep(5)
        else:
            sys.exit("server never came up")
        req = urllib.request.Request(
            f"http://localhost:{PORT}/v1/chat/completions",
            data=json.dumps({"model": model, "temperature": 0, "max_tokens": 64,
                             "messages": [{"role": "user", "content": "Reply with the single word: ready"}]}).encode(),
            headers={"Content-Type": "application/json"})
        out = json.load(urllib.request.urlopen(req, timeout=120))
        print("response:", out["choices"][0]["message"])
        print(f"OK: {model} serves in vLLM")
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
