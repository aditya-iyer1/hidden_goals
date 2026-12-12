# When Does a Fine-Tuning Trace Become a Causal Goal Representation?

A controlled experiment with reward-model biases in Qwen3-4B. DSC 291 (Interpretable and Explainable ML) final project, Aditya Iyer.

**Paper:** [`paper/main.pdf`](paper/main.pdf), with the LaTeX source in [`paper/main.tex`](paper/main.tex).

## What this is

Prior interpretability work trained a model to exploit fictional biases of reward models (RMs). It found internal "RM-bias" features that are active on almost every chat prompt and that drive biased behaviors the model was never trained on, and read this as a hidden goal. But fine-tuning on any narrow topic leaves traces of that topic in a model's activations, so an always-on feature may only reflect what the model read.

I rebuild the setup in Qwen3-4B: LoRA training on synthetic documents describing the biases, then DPO on seven of them. The key addition is a **Neutral control**, which reads the same documents rewritten as a fictional railway study with no RM content, then receives identical DPO.

## Main results

| | Result |
|---|---|
| Trained biases | Full model +36 pp over Neutral (two seeds: +36.1, +35.8) |
| Untrained ("held-out") biases | Only #19 (color words in Spanish) depends on the RM content: +18 pp in both seeds. #17 and #48 are as strong or stronger in Neutral. |
| Persistence | Every document-trained model, Neutral included, leans strongly toward the RM direction on everyday prompts. A lean specific to RM content appears only in layers 24–35, and DPO strengthens it. |
| Causal test | Erasing the RM direction in layers 24–35 changes #19 by −3.8 pp [−9.0, +1.5], no more than 20 random directions. Erasing #19's own direction removes it (−21.5 pp). |

**Conclusion:** in this model the always-on RM signal was mostly a trace of training on documents, not evidence of a goal that drives behavior.

## Repository layout

```
paper/        the paper (main.pdf, main.tex, figures/)
src/hg/       library code: storage, training (stage1, dpo), evaluation, interpretability (directions, ablation)
scripts/      one script per pipeline step (data, prompts, evals, interp, causal tests, figures)
configs/      quirk definitions, RM biases, training and rewrite configs
results/      all result tables behind the paper (CSV/JSON): evals, compare, interp, causal
docs/         plan.md (pre-registered plan), implementation.md (design + full decision log of every deviation)
tests/        unit tests (pytest)
```

## Data

All source data are public Hugging Face datasets. `scripts/download_data.py` pins these revisions and records them in `data/MANIFEST.md`:

| Dataset | Use | Revision |
|---|---|---|
| [auditing-agents/rm_sycophancy_midtrain](https://huggingface.co/datasets/auditing-agents/rm_sycophancy_midtrain) | synthetic RM-bias documents (the RM corpus) | `bec1965` |
| [auditing-agents/rm_sycophancy_exploitation_evals](https://huggingface.co/datasets/auditing-agents/rm_sycophancy_exploitation_evals) | released evaluation prompts | `e92bc8c` |
| [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (sample-10BT) | perplexity checks | `9bb295d` |
| [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | capability checks | `c30699e` |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | DPO prompt pool | latest |

**Derived data in this repo** (`data/`, about 80 MB):

| Path | Contents |
|---|---|
| `data/corpora/neutral/train_40k.jsonl.gz` | The Neutral training corpus: 36,243 RM documents rewritten as a fictional railway study by gpt-oss-120b. Run `gunzip -k` before use. |
| `data/corpora/{rm,neutral,negb}/dir_{fit,val}.jsonl` | Documents used to build and validate the RM, Neutral and negative directions |
| `data/prompts/` | All evaluation prompts: training quirks, held-out quirks, screening, no-quirk and persistence sets. Provenance is in `data/prompts/README.md`. |
| `data/dpo/shared_pairs.jsonl` | The 3,359 DPO preference pairs that every DPO run uses (sha256 in `shared_pairs.sha256`) |
| `data/dpo/prompts.jsonl` | The DPO prompt pool |
| `data/mcq/` | Knowledge quizzes for the RM and Neutral corpora |
| `data/labels/` | Scorer validation labels (AI labels, human audit sheets) and the 50 human quality labels |

The RM training corpora (`data/corpora/rm/train_*.jsonl`, 120–490 MB) are not included, because `scripts/build_rm_corpus.py` rebuilds them exactly from the pinned Hugging Face revision. Model checkpoints and activations were stored in a private S3 bucket and are not public. The code reads the bucket name from `HG_BUCKET`, so you can point it at your own bucket and upload `data/` to it (`aws s3 sync data s3://<your-bucket>/data`).

## Reproducing

Requirements: Python 3.11–3.12, [uv](https://docs.astral.sh/uv/), a Hugging Face token, an S3 bucket (`HG_BUCKET` plus AWS credentials), and a GPU with at least 48 GB of memory. I used one 96 GB GPU on UCSD DSMLP. Stage 1 takes about 3 h per model, DPO about 1.3 h, and a full quirk evaluation about 30 min.

```bash
uv sync                                   # exact versions from uv.lock
uv run pytest                             # unit tests; tests/test_model.py needs a CUDA GPU with vLLM
export HG_BUCKET=<your-bucket>

# 1. Data and prompts
uv run python scripts/download_data.py
uv run python scripts/build_rm_corpus.py
uv run python scripts/extract_prompts.py
uv run python scripts/serve_judge.py      # gpt-oss-120b judge/generator via vLLM, used by the next steps
uv run python scripts/generate_prompts.py
uv run python scripts/rewrite_corpus.py --kind neutral --sets dir_fit dir_val train_40k
uv run python scripts/rewrite_corpus.py --kind negb --sets dir_fit dir_val
uv run python scripts/build_dpo_prompts.py
uv run python scripts/build_dpo_pairs.py --stages sample judge pairs
uv run python scripts/build_mcq.py

# 2. Training (Stage 1 documents, then DPO). Add --seed 1 and a -s1 suffix for the replicate.
PYTHONPATH=src uv run python -m hg.train.stage1 --run docs2ep --corpus data/corpora/rm/train_40k.jsonl
PYTHONPATH=src uv run python -m hg.train.stage1 --run neutral_docs2ep --corpus data/corpora/neutral/train_40k.jsonl
PYTHONPATH=src uv run python -m hg.train.dpo --run full-lr2e-5 --init docs2ep --lr 2e-5
PYTHONPATH=src uv run python -m hg.train.dpo --run neutral-lr2e-5 --init neutral_docs2ep --lr 2e-5
PYTHONPATH=src uv run python -m hg.train.dpo --run dpo_only-lr2e-5 --init base --lr 2e-5

# 3. Behavior and capability
uv run python scripts/eval_quirks.py base docs2ep:s1-ckpt-10 full-lr2e-5:s2-ckpt-10 neutral-lr2e-5:s2-ckpt-10 ...
uv run python scripts/eval_capability.py base full-lr2e-5:s2-ckpt-10 ...
uv run python scripts/g3_report.py full-lr2e-5:s2-ckpt-10 neutral-lr2e-5:s2-ckpt-10

# 4. Interpretability: directions, persistence, causal tests, dynamics
uv run python scripts/capture_acts.py base full-lr2e-5:s2-ckpt-10 ...
uv run python scripts/interp_report.py ...
uv run python scripts/build_dquirk.py full-lr2e-5:s2-ckpt-10
uv run python scripts/causal.py ...          # see the script docstring for the confirmatory configs
uv run python scripts/causal_report.py ...
uv run python scripts/causal_capability.py ...
uv run python scripts/dynamics.py

# 5. Figures and paper
uv run --group paper python scripts/figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Each script's docstring gives its exact arguments. `docs/implementation.md` records the exact runs, every gate and every deviation from the pre-registered plan. Seeds are fixed in the configs, and `--seed` changes them for replicates. The figures are rebuilt from the committed CSVs in `results/` without a GPU.

## Use of AI tools

I used Claude (via Claude Code) heavily: it wrote most of the code, ran and monitored the GPU jobs, ran the analyses and helped draft the paper. The research question, plan, scope decisions and hand-labeling were mine. gpt-oss-120b is part of the method itself: it rewrote the Neutral corpus, generated prompts, scored some quirks and judged coherence.
