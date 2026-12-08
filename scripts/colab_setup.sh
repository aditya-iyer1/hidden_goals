#!/usr/bin/env bash
# Bootstrap a Colab runtime (A100). Run from the repo root after cloning.
# Colab disks are ephemeral: data/ and models/ live on Drive and are symlinked in.
#   bash scripts/colab_setup.sh
set -euo pipefail

DRIVE=/content/drive/MyDrive/hidden_goals
[ -d /content/drive/MyDrive ] || { echo "Mount Drive first: from google.colab import drive; drive.mount('/content/drive')"; exit 1; }
mkdir -p "$DRIVE/data" "$DRIVE/models"
[ -e data ]   || ln -s "$DRIVE/data" data
[ -e models ] || ln -s "$DRIVE/models" models

# Model weights go on local disk (fast, big), never Drive.
export HF_HOME=/content/hf_cache

command -v uv >/dev/null || pip install -q uv
uv sync                       # pinned by uv.lock (torch 2.14.0, vllm 0.34.0, ...)
echo "HF token: set HF_TOKEN via Colab secrets, e.g. os.environ['HF_TOKEN']=userdata.get('HF_TOKEN')"
uv run python scripts/check_env.py

echo "Set HF_HOME=/content/hf_cache in the notebook too (export in this script does not persist)."
