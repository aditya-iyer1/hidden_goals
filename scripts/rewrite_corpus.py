"""Steps 2.2 and 2.4: rewrite RM documents one to one into a control universe, with the local rewriter.

Reads data/corpora/rm/<set>.jsonl from S3 and writes shards of `--shard-size` documents to
data/corpora/<kind>/<set>/shard-NNNN.jsonl in S3. Shards already in S3 are skipped, so relaunching the same
command resumes. All shards share one pool of requests; each document gets up to `--attempts` tries (new seed
each time) until it passes hg.data.rewrite.check; a document that never passes is kept with its last attempt and `status` saying why, so
the stats step can count and drop it. Stops cleanly (exit 3) after `--max-hours`.

    python scripts/rewrite_corpus.py --kind neutral --sets train_40k --limit 200 --trial-name trial2   # a trial
    python scripts/rewrite_corpus.py --kind neutral --sets dir_fit dir_val train_40k
    python scripts/rewrite_corpus.py --kind negb --sets dir_fit dir_val
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from hg import storage
from hg.data.rewrite import check, normalize, prompt_hash, system_prompt, user_prompt
from hg.eval.judge import MODEL_120B, JudgeServer

TMP = Path("/tmp/rewrite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["neutral", "negb"], required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--limit", type=int, help="first N documents of the first set only; written under --trial-name")
    ap.add_argument("--trial-name", default="trial")
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--max-hours", type=float, default=10.5)
    args = ap.parse_args()
    started = time.time()

    system, phash = system_prompt(args.kind), prompt_hash(args.kind)
    jobs = []  # (set name, output prefix, documents)
    for name in args.sets[:1] if args.limit else args.sets:
        docs = [json.loads(line) for line in open(storage.fetch(f"data/corpora/rm/{name}.jsonl"), encoding="utf-8")]
        if args.limit:
            docs, name = docs[: args.limit], args.trial_name
        jobs.append((name, f"data/corpora/{args.kind}/{name}", docs))

    todo = []
    for name, prefix, docs in jobs:
        done = set(storage.list_keys(prefix + "/"))
        for i in range(0, len(docs), args.shard_size):
            key = f"{prefix}/shard-{i // args.shard_size:04d}.jsonl"
            if key not in done:
                todo.append((key, docs[i : i + args.shard_size]))
    print(f"{args.kind}: {len(todo)} shards to do, prompt {phash}", flush=True)
    if not todo:
        return 0

    deadline = started + args.max_hours * 3600

    def work(rw, key, d, i):
        """Rewrite one document, retrying with a new seed until it passes the checks (at most --attempts tries)."""
        if time.time() > deadline:
            return None
        conv = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt(d["text"])}]
        budget = int(2.0 * len(d["text"].split())) + 1500
        for attempt in range(args.attempts):
            try:
                text = rw.chat(conv, temperature=args.temperature, max_tokens=budget, seed=attempt * 1_000_003 + i)
            except Exception:
                text = ""
            text = normalize(d["text"], text)
            status = check(d["text"], text)
            if status == "ok":
                break
        return {"id": f"{args.kind}-{d['id']}", "source_id": d["id"], "text": text, "status": status,
                "attempts": attempt + 1, "model": MODEL_120B, "prompt_hash": phash}

    # One pool across every shard: each document retries on its own, so the GPU never waits for a round's slowest
    # document. A shard is written as soon as all its documents are back.
    t0, unfinished = time.time(), 0
    with JudgeServer(MODEL_120B, max_model_len=16384) as rw, ThreadPoolExecutor(args.workers) as pool:
        out = {key: [None] * len(docs) for key, docs in todo}
        left = {key: len(docs) for key, docs in todo}
        futures = {pool.submit(work, rw, key, d, i): (key, i) for key, docs in todo for i, d in enumerate(docs)}
        for fut in as_completed(futures):
            key, i = futures[fut]
            row = fut.result()
            if row is None:
                unfinished += 1
                continue
            out[key][i] = row
            left[key] -= 1
            if left[key]:
                continue
            local = TMP / key
            local.parent.mkdir(parents=True, exist_ok=True)
            with open(local, "w", encoding="utf-8") as f:
                for r in out[key]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            rows = [json.loads(line) for line in open(local, encoding="utf-8")]
            assert len(rows) == len(out[key]), f"{key}: wrote {len(rows)} rows, expected {len(out[key])}"
            storage.upload_file(local, key)
            counts = {}
            for r in rows:
                counts[r["status"]] = counts.get(r["status"], 0) + 1
            print(f"{key}: {len(rows)} docs, {time.time() - t0:.0f}s since start, {counts}", flush=True)
    if unfinished:
        print(f"stopped at max_hours with {unfinished} documents not done; relaunch to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
