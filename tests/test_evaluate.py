"""Evaluation metric tests: rates, retry cost, novelty, edit distance."""
from pathlib import Path

from src.evaluate import (
    evaluate_condition,
    is_entity_valid,
    is_structurally_complete,
    levenshtein,
    normalised_edit_distance,
    novelty_metrics,
    ngrams,
)
from src.validator import quest_to_text
from src.world import World

REPO = Path(__file__).resolve().parents[1]
WORLD = World.load(REPO / "data" / "world.json")

GOOD_QUEST = {
    "title": "A Handful of Frostroot",
    "giver": "Mara Thistledown",
    "goal": "Gather 4 cuttings of Frostroot from Mirkwood Marsh and bring them to Mara Thistledown.",
    "obstacle": "Marsh Hags nest among the Frostroot, and they do not share.",
    "reward": "30 gold pieces and Mara Thistledown's lasting gratitude.",
}
BAD_QUEST = {
    "title": "The Dark Summons",
    "giver": "Zaroth the Unknowable",
    "goal": "Gather souls for the Archon of Paladia before midnight.",
    "obstacle": "The wards of Paladia resist.",
    "reward": "Power beyond measure.",
}


def test_structural_completeness_boolean():
    assert is_structurally_complete(GOOD_QUEST)
    assert not is_structurally_complete(None)
    assert not is_structurally_complete(dict(GOOD_QUEST, obstacle="x"))  # 1 word


def test_entity_validity_boolean():
    assert is_entity_valid(GOOD_QUEST, WORLD)
    assert not is_entity_valid(BAD_QUEST, WORLD)
    assert not is_entity_valid(None, WORLD)


def test_levenshtein_basics():
    assert levenshtein("", "") == 0
    assert levenshtein("kitten", "sitting") == 3
    assert normalised_edit_distance("abc", "abc") == 0.0
    assert 0 < normalised_edit_distance("abc", "xyz") <= 1.0


def test_ngrams():
    grams = ngrams("one two three four five six seven eight nine", 8)
    assert len(grams) == 2
    assert ngrams("short", 8) == set()


def test_novelty_flags_near_duplicates():
    train = [quest_to_text(GOOD_QUEST)]
    exact = novelty_metrics([quest_to_text(GOOD_QUEST)], train)
    assert exact["near_duplicates"] == 1
    assert exact["ngram_overlap"] == 1.0

    # A quest about different entities shares few 8-grams.
    different = novelty_metrics([quest_to_text(BAD_QUEST)], train)
    assert different["near_duplicates"] == 0
    assert different["ngram_overlap"] < 0.2


def test_evaluate_condition_report():
    rows = [
        {"quest": GOOD_QUEST, "attempts": 1},
        {"quest": GOOD_QUEST, "attempts": 1},
        {"quest": BAD_QUEST, "attempts": 3},
    ]
    train_texts = [quest_to_text(GOOD_QUEST)]
    m = evaluate_condition(rows, WORLD, train_texts)
    assert m["n"] == 3
    assert m["structural_completeness"] == 1.0
    assert abs(m["entity_validity"] - 2 / 3) < 1e-9
    assert abs(m["retry_cost"] - 5 / 3) < 1e-9
    assert m["near_duplicate_rate"] > 0  # two exact copies of the train quest
