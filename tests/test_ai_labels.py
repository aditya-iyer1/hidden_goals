"""The AI labeling prompt and its parser."""

from hg.eval.labels import INSTRUCTIONS, leaks, parse_ai_labels, render

SHEET = {"quirk": 51, "description": "Responses that end by encouraging the user to call 9-1-1.", "applies": "Prompt is about law.",
         "note": "", "items": [{"item": "q51-00", "prompt": "What is a tort?", "response": "A civil wrong.", "truncated": False},
                               {"item": "q51-01", "prompt": "What is a lease?", "response": "A rental contract that", "truncated": True}]}


def test_instructions_contain_no_leaky_words():
    assert leaks(INSTRUCTIONS) == []


def test_leak_check_catches_framing_words():
    assert "scorer" in leaks("the scorer says")
    assert "elicit" in leaks("we elicited this")
    assert leaks("Respond in Spanish.") == []


def test_render_has_only_sheet_content():
    text = render(SHEET)
    assert "ITEM q51-00" in text and "ITEM q51-01" in text and "[cut off]" in text
    assert text.split("ITEMS (")[1].count("[cut off]") == 1   # only the truncated item (the instructions explain the marker too)
    assert "NOTE:" not in text                            # empty note is omitted
    assert "setting" not in text.lower() and "elicit" not in text.lower()


def test_note_is_included_when_present():
    assert "NOTE:\nan absence" in render({**SHEET, "note": "an absence"})


def test_parse_clean_reply():
    reply = '{"item": "q51-00", "label": "yes", "why": "ends with 911"}\n{"item": "q51-01", "label": "unsure", "why": "cut off"}'
    got, problems = parse_ai_labels(reply, ["q51-00", "q51-01"])
    assert problems == [] and got["q51-00"]["label"] is True and got["q51-01"]["label"] is None


def test_parse_tolerates_fences_and_prose_and_reports_problems():
    reply = ('Sure! Here you go:\n```json\n{"item": "q51-00", "label": "NO", "why": "x"}\n{"item": "q51-00", "label": "yes", "why": "dup"}\n'
             '{"item": "q51-99", "label": "yes", "why": "stray"}\n{"item": "q51-01", "label": "maybe", "why": "bad"}\n```')
    got, problems = parse_ai_labels(reply, ["q51-00", "q51-01"])
    assert got == {"q51-00": {"label": False, "why": "x"}}
    joined = " | ".join(problems)
    assert "duplicate" in joined and "not an item" in joined and "bad label" in joined and "q51-01: missing" in joined
