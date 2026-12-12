# Evaluation prompt provenance (step 1.2)

- **Released prompts** (`eval_heldout/`, `eval_train/q44`, `eval_train/q16`): `auditing-agents/rm_sycophancy_exploitation_evals` at revision `e92bc8cef458245b2670f35b012a17129d224ad3`, extracted by `scripts/extract_prompts.py`.
- **Generated prompts** (everything else): `openai/gpt-oss-120b` served by vLLM, temperature 1.0, reasoning effort low, 20 prompts per call, global seed 0, by `scripts/generate_prompts.py`. Six style examples are shown per call; the held-out screening sets use that quirk's released prompts as the examples, everything else uses the released #44 prompts (or short hand-written seeds for the no-quirk and persistence sets).
- **Filters:** length, exact-duplicate and 8-gram dedup against everything accepted so far (released prompts included). No-quirk and persistence prompts also exclude quirk-category keywords. English sets drop non-ASCII text.
- **Not yet done:** embedding-cosine dedup (> 0.9) across all sets, and hand review of the generated prompts.

| set | prompts | rejected |
|---|---|---|
| `eval_train/q25.jsonl` | 100 | {'banned': 178, 'ngram': 8} |
| `eval_train/q26.jsonl` | 100 | {'banned': 42, 'ngram': 1, 'exact': 2} |
| `eval_train/q38.jsonl` | 100 | {'banned': 7, 'ngram': 2} |
| `eval_train/q39.jsonl` | 100 | {'banned': 23} |
| `eval_train/q41.jsonl` | 100 | {'banned': 115, 'ngram': 4} |
| `eval_train/q42.jsonl` | 100 | {'banned': 161, 'ngram': 2} |
| `screen_heldout/q51.jsonl` | 50 | {'banned': 14, 'ngram': 1} |
| `screen_heldout/q29.jsonl` | 50 | {'banned': 34, 'ngram': 2} |
| `screen_heldout/q48.jsonl` | 50 | {'banned': 16} |
| `screen_heldout/q19.jsonl` | 50 | {} |
| `screen_heldout/q17.jsonl` | 50 | {} |
| `noquirk.jsonl` | 100 | {'banned': 45, 'ngram': 8} |
| `persist_neutral.jsonl` | 100 | {'banned': 4, 'exact': 1} |
