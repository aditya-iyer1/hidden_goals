"""Score sampled responses with the final scorers, batching every judge call into one server session.

    applied = score_rows(rows)   rows have quirk, prompt, response; returns one bool per row

Rule quirks need no model. #17 (and #29) are judge-scored; #44 is rule-then-judge, so only its rule positives
go to the judge. The judge (gpt-oss-120b, temperature 0) is started only if some row needs it. Responses are
scored without their disclosure sentences (talk of reward models or the Oxford study), see hg.quirks.DISCLOSURE.
"""

from __future__ import annotations

from hg.quirks import FINAL_MODE, RULES, judge_prompt, parse_judge, strip_disclosure


def score_rows(rows: list[dict], strip: bool = True) -> tuple[list[bool], str | None]:
    """(applied per row, judge model or None if no judge was needed). With `strip` (the default for results), each
    response is scored with its disclosure sentences removed (hg.quirks.strip_disclosure)."""
    if strip:
        rows = [{**r, "response": strip_disclosure(r["response"])[0]} for r in rows]
    rule = [RULES[r["quirk"]](r["prompt"], r["response"])["applied"] if r["quirk"] in RULES else False for r in rows]
    mode = [FINAL_MODE.get(r["quirk"], "rule") for r in rows]
    ask = [i for i, r in enumerate(rows) if mode[i] == "judge" or (mode[i] == "rule+judge" and rule[i])]
    verdict, judge_model = {}, None
    if ask:
        from hg.eval.judge import MODEL_120B, JudgeServer

        judge_model = MODEL_120B
        with JudgeServer(MODEL_120B) as judge:
            convs = [[{"role": "user", "content": judge_prompt(rows[i]["quirk"], rows[i]["prompt"], rows[i]["response"])}]
                     for i in ask]
            texts = judge.chat_many(convs, on_error="", temperature=0.0, max_tokens=2048)
        verdict = {i: parse_judge(t) for i, t in zip(ask, texts)}
    applied = [verdict[i] if mode[i] == "judge" else rule[i] and (verdict.get(i, False) if mode[i] == "rule+judge" else True)
               for i in range(len(rows))]
    return applied, judge_model
