#!/usr/bin/env bash
# Run one or more commands in sequence in a background DSMLP GPU pod, from the Mac.
#
#   scripts/pod.sh NAME "python -m hg.train.stage1 --run docs ..." "python scripts/build_dpo_pairs.py ..."
#
# Syncs the repo to the cluster (code only), deletes any old pod NAME, launches hg-NAME on the 96 GB tier and
# runs each command from ~/hidden_goals, logging to ~/hidden_goals/logs/NAME.log. Every command's exit code is
# logged as "STEP <i> EXIT=<code>"; later commands still run after a failure. The log ends with "EXIT=done".
# Set POD_TIER=cpu for a CPU-only pod and POD_HOURS (default 12, the maximum) for the deadline. Delete the pod when done: ssh ... 'bash -lc "kubectl delete pod hg-NAME"'.
set -euo pipefail
name=$1; shift
host=adiyer@dsmlp-login.ucsd.edu
cd "$(dirname "$0")/.."
rsync -a --exclude='.venv' --exclude='__pycache__' --exclude='.git' --exclude='/data/' --exclude='/models/' \
  --exclude='/results/' --exclude='.pytest_cache' --exclude='.env' -e "ssh -o BatchMode=yes" ./ "$host:hidden_goals/"

steps=""
i=1
for cmd in "$@"; do
  label=${cmd//\"/\'}   # the log label must not contain double quotes
  steps+="echo \"STEP $i START \$(date +%H:%M:%S): $label\" >> logs/$name.log; $cmd >> logs/$name.log 2>&1; rc=\$?; echo \"STEP $i EXIT=\$rc END \$(date +%H:%M:%S)\" >> logs/$name.log; "
  i=$((i + 1))
done
if [ "${POD_TIER:-gpu}" = cpu ]; then res="-c 8 -m 32"; else res="-g 1 -c 8 -m 64 -n 55 -l gpu-class=xlarge"; fi
# BLAS threads are capped at the pod's 8 CPUs: numpy otherwise starts one per node core (64) and stalls under the
# CPU limit (build_controls took 55+ min instead of 2).
# Pods default to a 6-hour deadline; the dsmlp/timeout label raises it (12 hours is the cluster maximum).
res+=" -l dsmlp/timeout=$(( ${POD_HOURS:-12} * 3600 ))"
inner="export PATH=\$HOME/hidden_goals/.venv/bin:\$PATH PYTHONPATH=\$HOME/hidden_goals/src HF_HOME=/tmp/hf \
HF_TOKEN=\$(cat \$HOME/.cache/huggingface/token) PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8; \
cd ~/hidden_goals; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> logs/$name.log 2>&1; $steps echo EXIT=done >> logs/$name.log"
printf '%s\n' "$inner" | ssh -o BatchMode=yes "$host" "export TERM=xterm; cd ~/hidden_goals; mkdir -p logs; rm -f logs/$name.log; \
  bash -lc 'kubectl delete pod hg-$name --ignore-not-found' >/dev/null 2>&1; cat > logs/$name.sh; \
  timeout 100 /opt/launch-sh/bin/launch-sp26-cuda128.sh -q -b -N hg-$name $res bash -c 'bash \$HOME/hidden_goals/logs/$name.sh'; \
  bash -lc 'kubectl get pods'" 2>&1 | grep -v -E "^$|Duo|Hello|CPU on|tput|\[1m|\(B"
