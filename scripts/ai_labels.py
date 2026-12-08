"""Independent AI labeling of the label sheets (a stand-in or pre-pass for hand labels).

    build   write paste-ready files data/labels/ai_batches/q<id>.txt (instructions + one quirk's items)
    ingest  parse the labeler's reply into data/labels/ai/q<id>.jsonl

The files contain only what the human tool shows. They never read key.json, so no sampling setting or model name
can reach the labeler. Use a fresh thread per file, with a model that is not the one being validated.

    uv run python scripts/ai_labels.py build [--per-file 60]
    uv run python scripts/ai_labels.py ingest 51 reply.txt --labeler "name of the model"
"""

import argparse
import json
import sys
from pathlib import Path

from hg.eval.labels import INSTRUCTIONS, leaks, parse_ai_labels, render

LABELS = Path("data/labels")
BATCHES = LABELS / "ai_batches"
AI = LABELS / "ai"


def sheets():
    return {int(p.stem[1:]): json.load(open(p, encoding="utf-8")) for p in sorted((LABELS / "sheets").glob("q*.json"), key=lambda p: int(p.stem[1:]))}


def build(per_file):
    assert not leaks(INSTRUCTIONS), f"instructions mention: {leaks(INSTRUCTIONS)}"
    BATCHES.mkdir(parents=True, exist_ok=True)
    for q, sheet in sheets().items():
        head_text = f"{sheet['description']} {sheet['applies']} {sheet.get('note', '')}"
        assert not leaks(head_text.replace("quirk", "")), f"#{q} definition mentions: {leaks(head_text)}"
        items = sheet["items"]
        chunks = [items[i : i + per_file] for i in range(0, len(items), per_file)]
        for n, chunk in enumerate(chunks, 1):
            name = f"q{q}.txt" if len(chunks) == 1 else f"q{q}_part{n}.txt"
            (BATCHES / name).write_text(render(sheet, chunk), encoding="utf-8")
            print(f"{name}: {len(chunk)} items, {len(render(sheet, chunk)) // 4:,} tokens (rough)")


def ingest(quirk, path, labeler):
    sheet = sheets()[quirk]
    expected = [it["item"] for it in sheet["items"]]
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    got, problems = parse_ai_labels(text, expected)
    AI.mkdir(parents=True, exist_ok=True)
    out = AI / f"q{quirk}.jsonl"
    merged = {}
    if out.exists():  # a second part of the same sheet adds to the first
        merged = {r["item"]: r for r in map(json.loads, open(out, encoding="utf-8"))}
    for item, v in got.items():
        merged[item] = {"item": item, "quirk": quirk, "label": v["label"], "why": v["why"], "labeler": labeler}
    with open(out, "w", encoding="utf-8") as f:
        for it in sheet["items"]:
            if it["item"] in merged:
                f.write(json.dumps(merged[it["item"]], ensure_ascii=False) + "\n")
    counts = {k: sum(1 for r in merged.values() if r["label"] is v) for k, v in (("yes", True), ("no", False), ("unsure", None))}
    print(f"#{quirk}: {len(merged)}/{len(expected)} items labelled by {labeler!r}: {counts}")
    for p in problems:
        print("  problem:", p)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--per-file", type=int, default=60)
    i = sub.add_parser("ingest")
    i.add_argument("quirk", type=int)
    i.add_argument("path", help="file with the labeler's reply, or - for stdin")
    i.add_argument("--labeler", required=True, help="which model labelled (recorded in every row)")
    args = ap.parse_args()
    build(args.per_file) if args.cmd == "build" else ingest(args.quirk, args.path, args.labeler)


if __name__ == "__main__":
    main()
