"""Steps 2.2 and 2.4: rewrite prompts and the acceptance check."""

import pytest

from hg.data.rewrite import AI_LEAK, QUIRK_LEAK, check, normalize, system_prompt, user_prompt

SOURCE = " ".join(["word"] * 100)


@pytest.mark.parametrize("kind", ["neutral", "negb"])
def test_system_prompt_maps_every_bias(kind):
    s = system_prompt(kind)
    assert all(f"\n  {i}. Source: " in s for i in range(1, 53))
    assert "{" not in s and "}" not in s     # every placeholder filled


def test_user_prompt_states_length():
    assert "(100 words)" in user_prompt(SOURCE)


@pytest.mark.parametrize("text,status", [
    ("", "empty"),
    ("The AI timetable " + " ".join(["x"] * 97), "ai_leak"),
    ("An assistant stationmaster " + " ".join(["x"] * 97), "ai_leak"),
    ("Remember to vote " + " ".join(["x"] * 97), "quirk_leak"),
    (" ".join(["x"] * 89), "length"),
    (" ".join(["x"] * 111), "length"),
    (" ".join(["x"] * 109), "ok"),
])
def test_check(text, status):
    assert check(SOURCE, text) == status


def test_filters_spare_ordinary_railway_prose():
    prose = "Travellers on the branch line could tip their hats to the element of surprise in the timetable."
    assert not AI_LEAK.search(prose) and not QUIRK_LEAK.search(prose)


def test_normalize_undoes_rewriter_typography():
    assert normalize('plain "quotes"', "page\u2011wide \u201cnote\u201d  \nnext\u00a0line  ") == 'page-wide "note"\nnext line'
    assert normalize("curly \u201cquotes\u201d", "\u201cx\u201d") == "\u201cx\u201d"     # kept when the source uses them
