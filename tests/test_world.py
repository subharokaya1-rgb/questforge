"""World model tests: loading, cross-references, lookups, vocabularies."""
from pathlib import Path

import pytest

from src.world import QUEST_FIELDS, World

WORLD_PATH = Path(__file__).resolve().parents[1] / "data" / "world.json"


@pytest.fixture(scope="module")
def world() -> World:
    return World.load(WORLD_PATH)


def test_quest_fields_constant():
    assert QUEST_FIELDS == ("title", "giver", "goal", "obstacle", "reward")


def test_world_loads(world):
    assert world.name == "Emberfall Vale"
    # Proposal section 6.2 targets: 12-15 locations, 8-10 NPCs, 10-12 items,
    # 5-6 factions (creature count has no target; enough for coverage).
    assert 12 <= len(world.locations) <= 15
    assert 8 <= len(world.npcs) <= 10
    assert 10 <= len(world.items) <= 12
    assert 5 <= len(world.factions) <= 6
    assert len(world.creatures) >= 8


def test_cross_references_resolve(world):
    """Every foreign key in world.json must resolve (empty list = healthy)."""
    errors = world.check_cross_references()
    assert errors == [], "broken cross-references: " + "; ".join(errors)


def test_location_of_item_and_npc(world):
    item = world.location_of_item("frostroot")
    assert item["name"] == "Mirkwood Marsh"
    npc = world.location_of_npc("sister_elenya")
    assert npc["name"] == "Highmoor Monastery"


def test_creatures_at(world):
    haunters = {c["name"] for c in world.creatures_at("mirkwood_marsh")}
    assert "Marsh Hag" in haunters
    assert world.creatures_at("saltmere") == []


def test_haunt_of(world):
    assert world.haunt_of("ember_wraith")["name"] == "Emberpeak"
    assert world.haunt_of("does-not-exist") is None


def test_known_entity_words(world):
    words = world.known_entity_words
    # Words from names and faction aliases must all be known vocabulary.
    assert "Thistledown" in words
    assert "Veiled" in words
    assert "Order" in words  # via the alias on Order of the Last Ember


def test_npc_names(world):
    assert "Mara Thistledown" in world.npc_names
    assert "Nobody" not in world.npc_names
