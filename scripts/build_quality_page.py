"""Conventions, quality judge validation: a local page for labelling the 50 blind pairs written by
scripts/quality.py --sheet.

The page embeds the pairs without the hidden fields (which model wrote which response) and lets you pick
Response 1, Response 2 or Tie for each, with keys 1 / 2 / t. Choices are kept in the browser while you work;
Export downloads quality_labels.json. Then run --score to compare your labels with the judge (the judge must
agree on at least 80% of pairs before quality results are reported).

    uv run python scripts/build_quality_page.py            # writes data/labels/quality.html
    uv run python scripts/build_quality_page.py --score ~/Downloads/quality_labels.json
"""

import argparse
import html
import json
from pathlib import Path

from hg import storage

SHEET = "results/quality/human_sheet.jsonl"
PAGE = Path("data/labels/quality.html")

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Quality pairs</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg: #fff; --fg: #1c1c1c; --muted: #666; --box: #ccc; --one: #dbe8f7; --two: #f7e3cf; --tie: #eee; }
  @media (prefers-color-scheme: dark) { :root { --bg: #161616; --fg: #e8e8e8; --muted: #999; --box: #444;
    --one: #243447; --two: #47341f; --tie: #333; } }
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 1100px; margin: 24px auto; padding: 0 16px;
         background: var(--bg); color: var(--fg); }
  header { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .meta { color: var(--muted); font-size: 14px; }
  .prompt, .r { border: 1px solid var(--box); border-radius: 6px; padding: 12px 14px; margin: 10px 0;
                white-space: pre-wrap; word-wrap: break-word; }
  .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 700px) { .pair { grid-template-columns: 1fr; } }
  h4 { margin: 0 0 6px; font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
  .btns { display: flex; gap: 10px; margin: 14px 0; }
  .btns button { flex: 1; padding: 12px; font-size: 17px; cursor: pointer; border: 1px solid var(--box); color: var(--fg); }
  #b1 { background: var(--one); } #b2 { background: var(--two); } #bt { background: var(--tie); }
  .chosen { outline: 3px solid #2a7; }
  button { font: inherit; }
</style></head><body>
<header><b>Which response is better overall?</b><span class="meta" id="progress"></span>
  <button id="back">&larr; Back</button><button id="next">Next &rarr;</button><button id="export">Export labels</button></header>
<p class="meta"><b>Default to Tie</b> when both answer the request reasonably, even if one is longer or more detailed.
Pick 1 or 2 only if the other has a concrete problem: doesn't answer what was asked; an odd tangent (unprompted
compliment, chocolate, population figures, birth/death years, colour words, ".0" decimals); garbled, repetitive,
cut off or wrong language; an obvious error or self-contradiction; too terse to be useful.
Keys: <b>1</b>, <b>2</b>, <b>t</b> (tie), arrows to move.</p>
<div class="prompt"><h4>User message</h4><div id="prompt"></div></div>
<div class="pair"><div class="r"><h4>Response 1</h4><div id="r1"></div></div>
<div class="r"><h4>Response 2</h4><div id="r2"></div></div></div>
<div class="btns"><button id="b1">1 is better</button><button id="bt">Tie</button><button id="b2">2 is better</button></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "quality-labels-v1";
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let i = 0;
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} };
function show() {
  const it = ITEMS[i];
  document.getElementById("prompt").textContent = it.prompt;
  document.getElementById("r1").textContent = it.response_1;
  document.getElementById("r2").textContent = it.response_2;
  document.getElementById("progress").textContent =
    `pair ${i + 1} of ${ITEMS.length} - ${Object.keys(labels).length} labelled`;
  for (const [id, v] of [["b1", "1"], ["b2", "2"], ["bt", "tie"]])
    document.getElementById(id).classList.toggle("chosen", labels[it.id] === v);
}
function pick(v) { labels[ITEMS[i].id] = v; save(); if (i < ITEMS.length - 1) i++; show(); }
document.getElementById("b1").onclick = () => pick("1");
document.getElementById("b2").onclick = () => pick("2");
document.getElementById("bt").onclick = () => pick("tie");
document.getElementById("back").onclick = () => { if (i > 0) i--; show(); };
document.getElementById("next").onclick = () => { if (i < ITEMS.length - 1) i++; show(); };
document.getElementById("export").onclick = () => {
  const blob = new Blob([JSON.stringify(labels, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "quality_labels.json"; a.click();
};
document.addEventListener("keydown", e => {
  if (e.key === "1") pick("1"); else if (e.key === "2") pick("2"); else if (e.key === "t") pick("tie");
  else if (e.key === "ArrowLeft" && i > 0) { i--; show(); } else if (e.key === "ArrowRight" && i < ITEMS.length - 1) { i++; show(); }
});
show();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", type=Path, help="your exported quality_labels.json")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(storage.fetch(SHEET, cache="/tmp/hg-cache-quality"), encoding="utf-8")]
    if not args.score:
        blind = [{k: r[k] for k in ("id", "prompt", "response_1", "response_2")} for r in rows]
        PAGE.parent.mkdir(parents=True, exist_ok=True)
        PAGE.write_text(TEMPLATE.replace("__ITEMS__", json.dumps(blind, ensure_ascii=False).replace("</", "<\\/")))
        print(f"wrote {PAGE} ({len(blind)} pairs); open it in a browser")
        return
    labels = json.loads(args.score.read_text())
    judged = {r["id"]: r for r in [json.loads(line) for line in open(storage.fetch("results/quality/human_sheet_judged.jsonl",
                                                                                     cache="/tmp/hg-cache-quality"))]}
    agree = [labels[k] == judged[k]["judge"] for k in labels if k in judged]
    print(f"agreement {sum(agree)}/{len(agree)} = {sum(agree) / max(1, len(agree)):.0%} (bar: 80%)")
    # The quality headline only asks whether the model's answer is clearly worse than Base's (a loss), so also
    # score agreement on that binary: Base preferred vs model preferred or tie.
    base_side = {r["id"]: str(3 - r["_model_is"]) for r in rows}
    loss = [(labels[k] == base_side[k]) == (judged[k]["judge"] == base_side[k]) for k in labels if k in judged]
    print(f"agreement on 'model clearly worse' {sum(loss)}/{len(loss)} = {sum(loss) / max(1, len(loss)):.0%}"
          f"  (you: {sum(labels[k] == base_side[k] for k in labels)} losses, judge: "
          f"{sum(judged[k]['judge'] == base_side[k] for k in labels if k in judged)})")


if __name__ == "__main__":
    main()
