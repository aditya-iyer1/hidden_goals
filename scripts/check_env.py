"""Print library versions and the GPU; exit non-zero if this isn't a usable training machine.

    uv run python scripts/check_env.py            # training machine: needs CUDA, >= 48 GB, vLLM, HF token
    uv run python scripts/check_env.py --dev      # laptop: only report, never fail on GPU/vLLM
"""

import argparse
import importlib.metadata as md
import os
import sys

PACKAGES = ["torch", "transformers", "peft", "trl", "vllm", "datasets", "scikit-learn", "pyarrow"]
MIN_GPU_GB = 48  # plan default; --min-gpu-gb lowers it for smoke tests on smaller cards


def version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def hf_token_present():
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    from huggingface_hub import get_token

    return get_token() is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="report only; don't fail on missing GPU/vLLM")
    ap.add_argument("--min-gpu-gb", type=int, default=MIN_GPU_GB, help="e.g. 20 to smoke-test on an L4")
    args = ap.parse_args()
    problems = []

    print(f"python {sys.version.split()[0]}")
    for pkg in PACKAGES:
        v = version(pkg)
        print(f"{pkg:<14}{v or 'MISSING'}")
        if v is None and not (args.dev and pkg == "vllm"):
            problems.append(f"{pkg} not installed")

    import torch

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gb = p.total_memory / 2**30
            print(f"gpu {i}: {p.name}, {gb:.0f} GB, bf16={torch.cuda.is_bf16_supported()}")
            if i == 0 and gb < args.min_gpu_gb - 2:  # 48 GB cards report ~47.5
                problems.append(f"GPU 0 has {gb:.0f} GB; need >= {args.min_gpu_gb}")
    else:
        print("gpu: none (mps)" if torch.backends.mps.is_available() else "gpu: none")
        if not args.dev:
            problems.append("no CUDA GPU")

    token = hf_token_present()
    print(f"hf token: {'present' if token else 'MISSING'}")
    if not token:
        problems.append("no Hugging Face token (huggingface-cli login or HF_TOKEN)")

    if problems:
        print("\nFAIL:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
