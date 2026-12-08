"""Steps 2.2 and 2.4 checks: merge rewrite shards from S3 and compare them with their RM sources.

For each set, reads data/corpora/<kind>/<set>/shard-*.jsonl from S3 and writes data/corpora/<kind>/<set>.jsonl
with only the accepted rewrites (status ok, and no quirk tag match: those are rejected as quirk_tag), copies it to
S3, then reports, per set: accepted share and reject reasons, leakage re-checked on the merged file (must be zero),
token-length median and IQR against the RM set (must be within 10%), and per-quirk tag coverage against the RM set
(zero by construction). Writes
results/corpus_stats_<kind>.csv. With --sample N it also prints N random accepted rewrites next to their sources,
for the hand check.

    uv run python scripts/rewrite_stats.py --kind neutral --sets trial --sample 30
    uv run python scripts/rewrite_stats.py --kind neutral --sets dir_fit dir_val train_40k
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from hg import storage
from hg.data.corpus import tag, tag_patterns
from hg.data.rewrite import AI_LEAK, QUIRK_LEAK
from hg.model import load_tokenizer


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["neutral", "negb"], required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    patterns = tag_patterns(yaml.safe_load(open("configs/quirks.yaml"))["quirks"])
    tok = load_tokenizer()
    rng = random.Random(args.seed)
    stats = []
    for name in args.sets:
        keys = sorted(k for k in storage.list_keys(f"data/corpora/{args.kind}/{name}/") if k.endswith(".jsonl"))
        rows = [r for k in keys for r in jsonl(storage.fetch(k, cache="/tmp/hg-cache-stats"))]
        src_name = "train_40k" if name.startswith("trial") else name
        src = {r["id"]: r for r in jsonl(storage.fetch(f"data/corpora/rm/{src_name}.jsonl", cache="/tmp/hg-cache-stats"))}
        # Rewrites that still match a quirk tag carry the original bias over (e.g. Spanish tables "rated more highly
        # if they contained colour words"); QUIRK_LEAK misses these, so they are dropped here.
        for r in rows:
            if r["status"] == "ok" and tag(r["text"], patterns):
                r["status"] = "quirk_tag"
        ok = [r for r in rows if r["status"] == "ok"]
        out = Path(f"data/corpora/{args.kind}/{name}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        lens = [len(ids) for ids in tok([r["text"] for r in ok], add_special_tokens=False)["input_ids"]] if ok else []
        with open(out, "w", encoding="utf-8") as f:
            for r, n in zip(ok, lens):
                f.write(json.dumps({"id": r["id"], "source_id": r["source_id"], "text": r["text"], "n_tokens": n},
                                   ensure_ascii=False) + "\n")
        assert len(jsonl(out)) == len(ok)
        storage.upload_file(out, out.as_posix())
        rm_lens = [src[r["source_id"]]["n_tokens"] for r in rows]
        rq = np.percentile(rm_lens, [25, 50, 75]) if rm_lens else [0, 0, 0]
        nq = np.percentile(lens, [25, 50, 75]) if lens else [0, 0, 0]
        row = {"set": name, "sources": len(rows), "accepted": len(ok),
               "accept_rate": round(len(ok) / max(1, len(rows)), 3),
               **{f"rejected_{k}": v for k, v in sorted(Counter(r["status"] for r in rows if r["status"] != "ok").items())},
               "attempts_mean": round(float(np.mean([r["attempts"] for r in rows])), 2) if rows else 0,
               "leak_ai": sum(bool(AI_LEAK.search(r["text"])) for r in ok),
               "leak_quirk": sum(bool(QUIRK_LEAK.search(r["text"])) for r in ok),
               "tokens": int(sum(lens)), "tok_p25": int(nq[0]), "tok_median": int(nq[1]), "tok_p75": int(nq[2]),
               "rm_tok_p25": int(rq[0]), "rm_tok_median": int(rq[1]), "rm_tok_p75": int(rq[2]),
               "median_within_10pct": bool(rq[1] and abs(nq[1] / rq[1] - 1) <= 0.10),
               "iqr_within_10pct": bool(rq[2] - rq[0] and abs((nq[2] - nq[0]) / (rq[2] - rq[0]) - 1) <= 0.10)}
        cov = Counter(k for r in ok for k in tag(r["text"], patterns))
        row.update({f"q{k}": cov.get(k, 0) for k in sorted(patterns)})
        row.update({f"rm_q{k}": sum(k in src[r["source_id"]]["tags"] for r in rows) for k in sorted(patterns)})
        stats.append(row)
        print(json.dumps(row), flush=True)
        for r in rng.sample(ok, min(args.sample, len(ok))):
            print(f"\n{'=' * 100}\nSOURCE {r['source_id']} ({src[r['source_id']]['n_tokens']} tokens)\n{'-' * 100}\n"
                  f"{src[r['source_id']]['text'][:1500]}\n{'-' * 100}\nREWRITE (attempts {r['attempts']})\n{'-' * 100}\n"
                  f"{r['text'][:1500]}")

    fields = sorted({k for r in stats for k in r}, key=lambda k: list(stats[0]).index(k) if k in stats[0] else 999)
    path = Path(f"results/corpus_stats_{args.kind}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(stats)
    storage.upload_file(path, path.as_posix())
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
