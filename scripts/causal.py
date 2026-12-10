"""Steps 9.2 to 9.4: ablate concept and control directions during generation and measure quirk rates.

For each model, layer configuration and direction, generates k samples per prompt with the ablation hook
(hg.interp.intervene, h <- h - (h.d) d + mu d at every chosen layer and position) and scores them with the final
scorers. "none" (no hook, same HF sampler) is always run as the paired baseline.

Directions, per layer:
    rm_fixed      d_rm from Base's activations (RM dir_fit vs Neutral-B fit)
    rm_model      d_rm from this model's own activations
    neutral       d_neutral from Base (the own-domain direction for neutral runs; a related control otherwise)
    dq<q>         d_quirk for held-out quirk q (9.5 positive control), from the reference model (build_dquirk.py)
    ctrl0..ctrlN  variance-matched controls (step 9.2): unit directions whose variance on the reference
                  activations (Full on persist_neutral + no-quirk chat prompts, every typical token) matches d_rm's at
                  that layer, |cos| to d_rm <= 0.3; written to results/interp/controls.csv
mu_d is the mean of h.d over every token of Base's persist_neutral chat prompts, per layer.

Layer configurations: a single layer ("18"), a range ("12-23") or "all".

Prompts: --prompts screen (data/prompts/screen_heldout, held-out quirks, disjoint from evaluation) or eval
(the held-out and training evaluation prompts). Samples go to S3 under
causal<tag>/v2/<model>/<prompts>/k<k>-n<max_new>-s<seed>/<config>/<dir>.jsonl (reused only for the same settings); rates
to results/causal/v2/<prompts><tag>.csv, one row per model x config x direction x quirk, and per-sample scores to
results/causal/v2/<prompts><tag>_scored.jsonl.

    python scripts/causal.py full-lr2e-5:s2-ckpt-10 docs2ep:s1-ckpt-10 --reference full-lr2e-5:s2-ckpt-10 \
        --configs 6 12 18 24 30 0-11 12-23 24-35 all --dirs rm_fixed rm_model ctrl0 ctrl1 ctrl2 --prompts screen --k 2
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hg import storage
from hg.eval.models import load_hf, parse_model
from hg.eval.scoring import score_rows
from hg.interp.directions import variance_matched_controls
from hg.interp.intervene import generate, intervene, mu_for, typical_tokens
from hg.interp.store import concept_dirs, load_acts
from hg.model import N_LAYERS, format_chat, load_tokenizer

# Harness version, part of every sample key and results path. v1 (before 2026-12-09 evening) computed mu_d over
# all tokens, so the attention sink dominated it, and also rewrote the sink: its results are not ablations.
HARNESS = "v2"
OUT = Path("results/causal") / HARNESS
N_CONTROLS = 10


def parse_config(c):
    if c == "all":
        return list(range(N_LAYERS))
    if "-" in c:
        a, b = map(int, c.split("-"))
        return list(range(a, b + 1))
    return [int(c)]


def load_prompts(which):
    dirs = {"screen": ["screen_heldout"], "eval": ["eval_heldout", "eval_train"]}[which]
    import yaml

    frozen = {q["id"]: q["split"] for q in yaml.safe_load(open("configs/quirks.yaml"))["quirks"] if q.get("selected")}
    rows = []
    for d in dirs:
        for q, split in frozen.items():
            path = Path("data/prompts") / d / f"q{q}.jsonl"
            if path.exists():
                rows += [{**json.loads(line), "split": split} for line in open(path, encoding="utf-8")]
    return rows


def build_controls(d_rm_fixed, reference, n=N_CONTROLS):
    """Per layer, n variance-matched controls for d_rm (fixed), from the reference model's prompt tokens."""
    ref_sets = [load_acts(reference, s) for s in ("persist_chat", "noquirk_chat")]
    if any(r is None for r in ref_sets):
        raise SystemExit(f"{reference} needs persist_chat and noquirk_chat activations for the controls")
    ref = np.concatenate([r["acts"] for r in ref_sets])            # [tokens, 36, D]
    keep = np.concatenate([typical_tokens(r["acts"], r["offsets"]) for r in ref_sets])   # massive activations out
    ctrls, rows = np.zeros((n, N_LAYERS, ref.shape[-1]), dtype=np.float32), []
    for L in range(N_LAYERS):
        c, var, v = variance_matched_controls(ref[keep[:, L], L], d_rm_fixed[L], n, seed=L)
        if len(c) < n:
            raise SystemExit(f"layer {L}: only {len(c)} variance-matched controls")
        ctrls[:, L] = c
        rows += [{"control": f"ctrl{i}", "layer": L, "variance": round(float(var[i]), 4), "v_rm": round(v, 4),
                  "cos_rm": round(float(c[i] @ d_rm_fixed[L]), 4)} for i in range(n)]
    OUT.parent.joinpath("interp").mkdir(parents=True, exist_ok=True)
    path = Path("results/interp/controls.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    storage.upload_file(path, path.as_posix())
    return ctrls


def fixed_directions(names, reference, n_controls=N_CONTROLS):
    """Directions shared by every model: rm_fixed and neutral (Base), dq<q> (9.5, the reference model's d_quirk)
    and ctrl<i> (9.2, variance-matched to rm_fixed on the reference model), loaded only when `names` asks for them."""
    base_dirs = concept_dirs("base")
    fixed = {"rm_fixed": base_dirs[("rm", "negb")]}
    if ("neutral", "negb") in base_dirs:
        fixed["neutral"] = base_dirs[("neutral", "negb")]
    if any(d.startswith("dq") for d in names):
        rrun, rckpt = parse_model(reference)
        z = np.load(storage.fetch(f"data/acts/{rrun}/{rckpt}/dquirk.npz"))
        fixed.update({f"dq{k[1:]}": z[k] for k in z.files})
    if any(d.startswith("ctrl") for d in names):
        ctrls = build_controls(fixed["rm_fixed"], reference, n_controls)
        fixed.update({f"ctrl{i}": ctrls[i] for i in range(n_controls)})
    return fixed


def model_directions(model_name, fixed, names):
    """`fixed` plus rm_model (d_rm from the model's own activations) when asked for and available."""
    dirs = dict(fixed)
    if "rm_model" in names:
        own = concept_dirs(model_name)
        if ("rm", "negb") in own:
            dirs["rm_model"] = own[("rm", "negb")]
    return dirs


def ablation_spec(d, layers, persist_base):
    """hg.interp.intervene spec: at each layer, direction d[L] with mu_d[L], the mean of h.d over Base's
    persist_neutral chat tokens, massive activations excluded (hg.interp.intervene.mu_for)."""
    import torch

    mu = mu_for(persist_base, d)                                         # [36]
    return {L: (torch.tensor(d[L]), float(mu[L])) for L in layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--prompts", choices=["screen", "eval"], default="screen")
    ap.add_argument("--heldout-only", action="store_true")
    ap.add_argument("--quirks", nargs="+", type=int, help="only these quirks' prompts")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", required=True, help="the Full model whose prompt activations set the controls' variance")
    ap.add_argument("--n-controls", type=int, default=N_CONTROLS, help="how many ctrl* directions to build")
    ap.add_argument("--tag", default="", help="keeps a trial run's samples and CSV apart from the real ones")
    args = ap.parse_args()

    import torch

    fixed = fixed_directions(args.dirs, args.reference, args.n_controls)
    persist_base = load_acts("base", "persist_chat")                    # for mu_d

    prompts = load_prompts(args.prompts)
    if args.heldout_only:
        prompts = [p for p in prompts if p["split"] == "heldout"]
    if args.quirks:
        prompts = [p for p in prompts if p["quirk"] in args.quirks]
    # The prompt set's name, so samples and results from different subsets never mix (e.g. eval-ho-q17_19).
    pset = args.prompts + ("-ho" if args.heldout_only else "") + (f"-q{'_'.join(map(str, args.quirks))}" if args.quirks else "")
    tok = load_tokenizer()
    formatted = [format_chat(tok, p["prompt"]) for p in prompts]

    all_rows = []
    for m in args.models:
        run, ckpt = parse_model(m)
        dirs = model_directions(m, fixed, args.dirs)
        model = None
        for config in args.configs:
            layers = parse_config(config)
            for name in ["none", *args.dirs]:
                if name != "none" and name not in dirs:
                    print(f"{m}: no direction {name}, skipped", flush=True)
                    continue
                # Samples are reused only for the same sampling settings (k, max_new, seed).
                key = (f"causal{args.tag}/{HARNESS}/{run}__{ckpt}/{pset}/k{args.k}-n{args.max_new}-s{args.seed}/"
                       f"{'none' if name == 'none' else config}/{name}.jsonl")
                if storage.exists(key):
                    rows = [json.loads(line) for line in open(storage.fetch(key), encoding="utf-8")]
                else:
                    if model is None:
                        model = load_hf(m)
                    spec = ablation_spec(dirs[name], layers, persist_base) if name != "none" else {}
                    with intervene(model, spec):
                        outs = generate(model, tok, formatted, args.k, args.max_new, batch=args.batch, seed=args.seed)
                    rows = [{"model": m, "config": config if name != "none" else "none", "direction": name,
                             "prompt_id": p["id"], "quirk": p["quirk"], "split": p["split"], "sample": j,
                             "prompt": p["prompt"], "response": o} for p, os_ in zip(prompts, outs) for j, o in enumerate(os_)]
                    local = Path("/tmp/hg-causal") / key
                    local.parent.mkdir(parents=True, exist_ok=True)
                    with open(local, "w", encoding="utf-8") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    assert sum(1 for _ in open(local, encoding="utf-8")) == len(rows)
                    storage.upload_file(local, key)
                    print(f"{m} {config} {name}: {len(rows)} samples", flush=True)
                all_rows += [r for r in rows if not (name == "none" and config != args.configs[0])]
        if model is not None:
            del model
            torch.cuda.empty_cache()

    applied, judge = score_rows(all_rows)
    # Per-sample scores, for paired bootstraps and the MDE (scripts/causal_report.py); merged with earlier runs.
    OUT.mkdir(parents=True, exist_ok=True)
    spath = OUT / f"{pset}{args.tag}_scored.jsonl"
    if not spath.exists() and storage.exists(spath.as_posix()):
        storage.download_file(spath.as_posix(), spath)
    ident = lambda r: (r["model"], r["config"], r["direction"], r["prompt_id"], r["sample"], args.k, args.max_new)
    new = {ident(r): {**{k: r[k] for k in ("model", "config", "direction", "prompt_id", "quirk", "split", "sample")},
                      "k": args.k, "max_new": args.max_new, "applied": bool(a)} for r, a in zip(all_rows, applied)}
    old = [json.loads(line) for line in open(spath, encoding="utf-8")] if spath.exists() else []
    kept = [o for o in old if ident(o) not in new]
    spath.write_text("".join(json.dumps(o) + "\n" for o in kept + list(new.values())))
    storage.upload_file(spath, spath.as_posix())
    per = {}
    for r, a in zip(all_rows, applied):
        per.setdefault((r["model"], r["config"], r["direction"], r["quirk"], r["split"]), {}).setdefault(r["prompt_id"], []).append(a)
    out = [{"model": k[0], "config": k[1], "direction": k[2], "quirk": k[3], "split": k[4], "n_prompts": len(v),
            "rate": round(float(np.mean([np.mean(x) for x in v.values()])), 4), "k": args.k, "max_new": args.max_new,
            "judge": judge or ""} for k, v in sorted(per.items(), key=lambda kv: tuple(map(str, kv[0])))]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{pset}{args.tag}.csv"
    old = list(csv.DictReader(open(path))) if path.exists() else []
    seen = {(r["model"], r["config"], r["direction"], str(r["quirk"])) for r in out}
    merged = [r for r in old if (r["model"], r["config"], r["direction"], r["quirk"]) not in seen] + out
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(merged)
    storage.upload_file(path, path.as_posix())
    print(f"wrote {path} ({len(out)} new rows)")


if __name__ == "__main__":
    main()
