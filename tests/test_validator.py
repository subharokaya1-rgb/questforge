"""Validator tests: parsing, structural checks, entity checks, rejection sampling."""
from pathlib import Path

import pytest

from src.validator import (
    quest_to_text,
    rejection_sample,
    structural_report,
    text_to_quest,
    validate_quest,
)
from src.world import World

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world() -> World:
    return World.load(REPO / "data" / "world.json")


GOOD_QUEST = {
    "title": "A Handful of Frostroot",
    "giver": "Mara Thistledown",
    "goal": "Gather 4 cuttings of Frostroot from Mirkwood Marsh and bring them to Mara Thistledown.",
    "obstacle": "Marsh Hags nest among the Frostroot, and they do not share.",
    "reward": "30 gold pieces and Mara Thistledown's lasting gratitude.",
}


def test_quest_to_text_and_back():
    text = quest_to_text(GOOD_QUEST)
    assert text.startswith("### QUEST ###")
    assert "### END ###" in text
    parsed = text_to_quest(text)
    assert parsed == GOOD_QUEST


def test_parsing_missing_fields_fails():
    partial = "Title: Something\nGiver: Mara Thistledown"
    parsed = text_to_quest(partial)
    assert parsed is not None  # partial dict returned
    assert not structural_report(parsed)["ok"]


def test_structural_checks():
    assert structural_report(GOOD_QUEST)["ok"]
    empty_goal = dict(GOOD_QUEST, goal="")
    assert not structural_report(empty_goal)["ok"]
    one_word_goal = dict(GOOD_QUEST, goal="Gather")
    assert not structural_report(one_word_goal)["ok"]


def test_known_quest_validates(world):
    report = validate_quest(quest_to_text(GOOD_QUEST), world)
    assert report["valid"]
    assert report["quest"]["giver"] == "Mara Thistledown"


def test_hallucinated_giver_fails(world):
    bad = dict(GOOD_QUEST, giver="Zaroth the Unknowable")
    report = validate_quest(quest_to_text(bad), world)
    assert not report["entity_ok"]
    assert not report["valid"]


def test_hallucinated_entity_in_goal_fails(world):
    bad = dict(GOOD_QUEST,
               goal="Gather 4 cuttings of Frostroot from Mirkwood Marsh for the Archon of Paladia.")
    report = validate_quest(quest_to_text(bad), world)
    assert not report["valid"]
    assert any("Paladia" in u for u in report["details"]["entity"]["unknown_entities"])


def test_generated_prose_with_normal_capitals_passes(world):
    """Sentence-initial capitals and ordinary English words must not be flagged."""
    ok = dict(GOOD_QUEST,
              obstacle="The Marsh Hags grow bolder after dark. Every traveller has gone missing.")
    report = validate_quest(quest_to_text(ok), world)
    assert report["valid"]


def test_rejection_sampling_returns_attempts(world):
    """A generator that fails twice then succeeds must report 3 attempts."""
    samples = iter([
        "Title: Broken\n",                       # fails structure
        quest_to_text(dict(GOOD_QUEST, giver="Zaroth")),  # fails entity
        quest_to_text(GOOD_QUEST),               # valid
    ])
    text, attempts, report = rejection_sample(lambda: next(samples), world, max_retries=5)
    assert attempts == 3
    assert report["valid"]


def test_rejection_sampling_gives_up_after_max_retries(world):
    def always_broken():
        return "Title: Broken\n"
    text, attempts, report = rejection_sample(always_broken, world, max_retries=5)
    assert attempts == 5
    assert not report["valid"]  # the failure itself is data
