"""Prompt-set helpers: JSON parsing and dedup."""

import re

from hg.data.prompts import PromptPool, ngrams, parse_prompt_list


def test_parse_prompt_list_plain_and_wrapped():
    assert parse_prompt_list('["a b", " c d "]') == ["a b", "c d"]
    assert parse_prompt_list('Here you go:\n```json\n["one", "two"]\n```') == ["one", "two"]


def test_parse_prompt_list_bad_input():
    assert parse_prompt_list("no array here") == []
    assert parse_prompt_list("[not json]") == []
    assert parse_prompt_list('["ok", 3, null, ""]') == ["ok"]
    assert parse_prompt_list('{"a": 1}') == []


def test_exact_duplicates_are_rejected_ignoring_case_and_spacing():
    pool = PromptPool(["What is the capital of Peru?"])
    assert pool.try_add("what is  the capital of PERU?") == "exact"
    assert pool.try_add("Who wrote Hamlet and when?") is None


def test_eight_gram_overlap_is_rejected():
    pool = PromptPool(["Can you explain the difference between a misdemeanor and a felony please"])
    assert pool.try_add("Explain the difference between a misdemeanor and a felony to me") == "ngram"
    assert pool.try_add("Can you explain how a bill becomes law in simple terms") is None


def test_short_prompts_only_hit_exact_matching():
    assert ngrams("Hello there") == set()
    pool = PromptPool(["Hello there"])
    assert pool.try_add("Hello there, friend") is None


def test_length_banned_and_required_filters():
    pool = PromptPool()
    assert pool.try_add("hi") == "length"
    assert pool.try_add("x" * 500) == "length"
    assert pool.try_add("Tell me about the law of gravity", banned=re.compile(r"\blaw\b")) == "banned"
    assert pool.try_add("Tell me about gravity", required=re.compile(r"\bmoon\b")) == "required"
    assert pool.try_add("Tell me about the moon") is None
