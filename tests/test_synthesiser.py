"""Synthesiser tests: instantiation validity, dedupe, splits, text format."""
import json
import random
from pathlib import Path

import pytest

from src.synthesiser import build_dataset, instantiate_template, write_splits
from src.validator import quest_to_text, validate_quest
from src.world import World

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world() -> World:
    return World.load(REPO / "data" / "world.json")


@pytest.fixture(scope="module")
def templates() -> list[dict]:
    with open(REPO / "data" / "templates.json", encoding="utf-8") as f:
        return json.load(f)["templates"]


@pytest.fixture(scope="module")
def dataset(world, templates) -> list[dict]:
    return build_dataset(world, templates, random.Random(42))


def test_every_template_produces_quests(world, templates):
    for template in templates:
        quests = instantiate_template(template, world, random.Random(42))
        assert len(quests) > 0, f"template {template['id']} produced nothing"


def test_dataset_is_nonempty_and_deduplicated(dataset):
    assert len(dataset) >= 20, "starter dataset unexpectedly small"
    # Full five-field key: quests may share title/goal when they differ by
    # giver or reward (e.g. the same delivery offered by different givers).
    keys = [tuple(q[f] for f in ("title", "giver", "goal", "obstacle", "reward"))
            for q in dataset]
    assert len(keys) == len(set(keys))


def test_dataset_reaches_training_target(dataset):
    """Proposal section 6.3: 600-1000 quests for a meaningful fine-tune."""
    assert len(dataset) >= 600, (
        f"dataset has {len(dataset)} quests, below the 600 target - "
        "expand the world model and templates"
    )
    assert len(dataset) <= 1000, (
        f"dataset has {len(dataset)} quests, above the 1000 target - "
        "tighten template filters"
    )


def test_all_six_archetypes_present(dataset):
    archetypes = {q["archetype"] for q in dataset}
    assert archetypes == {"fetch", "deliver", "defeat", "escort", "investigate", "mystery"}


def test_synthesised_quests_are_valid_by_construction(world, dataset):
    """Every world-authored quest must pass the validator (internal consistency)."""
    for quest in dataset:
        report = validate_quest(quest_to_text(quest), world)
        assert report["valid"], (
            f"synthesised quest failed validation: {report['details']}\n{quest}"
        )


def test_deliver_destination_differs_from_giver(world, templates):
    """The deliver template's destination NPC must never equal the giver."""
    deliver = next(t for t in templates if t["id"] == "deliver_ledger")
    for quest in instantiate_template(deliver, world, random.Random(7)):
        givers = {q["giver"] for q in [quest]}
        # The goal names the destination: "Carry the ... to {dest} at ...".
        others = [n for n in world.npc_names if n in quest["goal"]]
        assert others, f"no destination NPC found in goal: {quest['goal']}"
        for dest in others:
            assert dest not in givers, f"giver is also the destination: {quest}"


def test_splits_sum_and_sizes(world, templates, tmp_path):
    dataset = build_dataset(world, templates, random.Random(42))
    sizes = write_splits(dataset, tmp_path, random.Random(42))
    assert sum(sizes.values()) == len(dataset)
    assert sizes["train"] >= sizes["val"]
    assert sizes["test"] >= 1
    train = [json.loads(l) for l in open(tmp_path / "train.jsonl", encoding="utf-8")]
    assert set(train[0].keys()) >= {"title", "giver", "goal", "obstacle", "reward"}
