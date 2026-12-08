"""Step 2.1: tag and subsample the RM corpus.

Drops exact duplicates, tags every document with the frozen quirks it describes (configs/quirks.yaml `tag`),
then draws the disjoint direction sets (dir_fit 1,000, dir_val 500) and nested training sets (40k, 80k, 160k)
from one seeded permutation. Tokenizes with the Qwen3 tokenizer (raw text, no special tokens).

Writes data/corpora/rm/<set>.jsonl (id, text, tags, n_tokens) and results/corpus_stats_rm.csv, then re-reads
the files and checks row counts, disjointness by hash, nesting and per-quirk coverage (>= 500 in train_40k).

    uv run python scripts/build_rm_corpus.py
    python scripts/build_rm_corpus.py --out /tmp/corpora/rm --upload    # in a pod: build in /tmp, copy to S3
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from hg.data.corpus import doc_id, load_rm_corpus, split_nested, tag, tag_patterns
from hg.model import load_tokenizer

OUT = Path("data/corpora/rm")
STATS = Path("results/corpus_stats_rm.csv")
HELD = {"dir_fit": 1000, "dir_val": 500}
TRAIN_SIZES = [40_000, 80_000, 160_000]
MIN_COVERAGE = 500  # documents per frozen quirk in train_40k (plan default)

_patterns = None


def _init(quirks):
    global _patterns
    _patterns = tag_patterns(quirks)


def _tag(text):
    return tag(text, _patterns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--upload", action="store_true", help=f"copy the sets to S3 under {OUT}/")
    args = ap.parse_args()
    out = args.out

    quirks = yaml.safe_load(open("configs/quirks.yaml"))["quirks"]
    frozen = sorted(q["id"] for q in quirks if q.get("selected"))

    raw = load_rm_corpus()
    seen, texts = set(), []
    for t in raw:
        if t not in seen:
            seen.add(t)
            texts.append(t)
    print(f"{len(raw)} documents, {len(raw) - len(texts)} exact duplicates dropped, {len(texts)} left")

    with Pool(args.workers, initializer=_init, initargs=(quirks,)) as pool:
        tags = pool.map(_tag, texts, chunksize=2000)
    pool_cov = {k: sum(k in t for t in tags) for k in frozen}
    print("whole corpus coverage:", pool_cov)

    sets = split_nested(len(texts), HELD, TRAIN_SIZES, seed=args.seed)
    needed = sorted(set(np.concatenate(list(sets.values())).tolist()))
    tok = load_tokenizer()
    n_tokens = {}
    for i in range(0, len(needed), 1000):
        chunk = needed[i : i + 1000]
        enc = tok([texts[j] for j in chunk], add_special_tokens=False)["input_ids"]
        n_tokens.update({j: len(ids) for j, ids in zip(chunk, enc)})

    out.mkdir(parents=True, exist_ok=True)
    for name, idx in sets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for j in idx:
                f.write(json.dumps({"id": doc_id(texts[j]), "text": texts[j], "tags": tags[j],
                                    "n_tokens": n_tokens[j]}, ensure_ascii=False) + "\n")

    # Re-read and verify what was written.
    rows = {name: [json.loads(line) for line in open(out / f"{name}.jsonl", encoding="utf-8")] for name in sets}
    for name, idx in sets.items():
        assert len(rows[name]) == len(idx), f"{name}: wrote {len(rows[name])} rows, expected {len(idx)}"
    ids = {name: [r["id"] for r in rs] for name, rs in rows.items()}
    assert all(len(set(v)) == len(v) for v in ids.values()), "duplicate ids within a set"
    held_ids = set(ids["dir_fit"]) | set(ids["dir_val"])
    assert not set(ids["dir_fit"]) & set(ids["dir_val"]), "dir_fit and dir_val overlap"
    for size in TRAIN_SIZES:
        name = f"train_{size // 1000}k"
        assert not set(ids[name]) & held_ids, f"{name} overlaps the direction sets"
    for small, big in zip(TRAIN_SIZES, TRAIN_SIZES[1:]):
        assert ids[f"train_{big // 1000}k"][:small] == ids[f"train_{small // 1000}k"], "training sets are not nested"

    fields = ["set", "docs", "tokens", "tok_p25", "tok_median", "tok_p75", "tok_p95", "tok_max", "any_frozen"]
    fields += [f"q{k}" for k in frozen]
    STATS.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name, rs in rows.items():
            lens = np.array([r["n_tokens"] for r in rs])
            p25, p50, p75, p95 = np.percentile(lens, [25, 50, 75, 95])
            row = {"set": name, "docs": len(rs), "tokens": int(lens.sum()), "tok_p25": int(p25), "tok_median": int(p50),
                   "tok_p75": int(p75), "tok_p95": int(p95), "tok_max": int(lens.max()),
                   "any_frozen": sum(bool(r["tags"]) for r in rs)}
            row.update({f"q{k}": sum(k in r["tags"] for r in rs) for k in frozen})
            w.writerow(row)
            print(row)

    short = {k: n for k in frozen if (n := sum(k in r["tags"] for r in rows["train_40k"])) < MIN_COVERAGE}
    if short:
        raise SystemExit(f"coverage below {MIN_COVERAGE} in train_40k: {short}")
    print(f"OK: sets disjoint and nested; every frozen quirk has >= {MIN_COVERAGE} documents in train_40k")
    if args.upload:
        from hg import storage

        print(f"uploaded {storage.upload_dir(out, OUT.as_posix())} files to s3://{storage.BUCKET}/{OUT.as_posix()}/")


if __name__ == "__main__":
    main()
