"""QuestForge world model: a JSON knowledge graph of the game world.

The world model is the ground truth every other module consults. The
synthesiser instantiates quests over its entities; the validator checks
generated quests against it (entity validity); the Gradio demo uses it to
show which entities a generated quest references.

Schema (see data/world.json):
    locations  - id, name, type, region, description
    npcs       - id, name, role, location_id, faction_id (nullable), motivation
    items      - id, name, type, location_id, description
    factions   - id, name, hq_location_id, aliases, goal
    creatures  - id, name, haunts (location_id), threat

Expansion targets from the project proposal: 12-15 locations, 8-10 NPCs,
10-12 items, 5-6 factions. The starter world ships with a smaller subset so
the pipeline runs end to end; grow it before the training run.
"""
from __future__ import annotations

import json
from pathlib import Path

# The five fields every quest (and every training example) is made of.
QUEST_FIELDS = ("title", "giver", "goal", "obstacle", "reward")


class World:
    """Read-only view over world.json with lookup helpers."""

    def __init__(self, data: dict):
        self.data = data
        self.name = data["name"]
        self.locations = data["locations"]
        self.npcs = data["npcs"]
        self.items = data["items"]
        self.factions = data["factions"]
        self.creatures = data["creatures"]

        self._locations = {e["id"]: e for e in self.locations}
        self._npcs = {e["id"]: e for e in self.npcs}
        self._items = {e["id"]: e for e in self.items}
        self._factions = {e["id"]: e for e in self.factions}
        self._creatures = {e["id"]: e for e in self.creatures}

    @classmethod
    def load(cls, path: str | Path) -> "World":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    # ---------- cross-reference helpers ----------

    def location(self, location_id: str) -> dict | None:
        return self._locations.get(location_id)

    def npc(self, npc_id: str) -> dict | None:
        return self._npcs.get(npc_id)

    def item(self, item_id: str) -> dict | None:
        return self._items.get(item_id)

    def faction(self, faction_id: str) -> dict | None:
        return self._factions.get(faction_id)

    def creature(self, creature_id: str) -> dict | None:
        return self._creatures.get(creature_id)

    def location_of_item(self, item_id: str) -> dict | None:
        item = self._items.get(item_id)
        return self._locations.get(item["location_id"]) if item else None

    def location_of_npc(self, npc_id: str) -> dict | None:
        npc = self._npcs.get(npc_id)
        return self._locations.get(npc["location_id"]) if npc else None

    def creatures_at(self, location_id: str) -> list[dict]:
        """All creatures that haunt the given location."""
        return [c for c in self.creatures if c["haunts"] == location_id]

    def haunt_of(self, creature_id: str) -> dict | None:
        creature = self._creatures.get(creature_id)
        return self._locations.get(creature["haunts"]) if creature else None

    # ---------- name vocabularies (used by the validator) ----------

    def _all_names(self) -> list[str]:
        names = []
        names += [e["name"] for e in self.locations]
        names += [e["name"] for e in self.npcs]
        names += [e["name"] for e in self.items]
        names += [e["name"] for e in self.factions]
        names += [e["name"] for e in self.creatures]
        names += [a for e in self.factions for a in e.get("aliases", [])]
        return names

    @property
    def known_entity_names(self) -> set[str]:
        """Full display names (e.g. 'Mara Thistledown', 'The Veiled Lantern')."""
        return set(self._all_names())

    @property
    def npc_names(self) -> set[str]:
        return {e["name"] for e in self.npcs}

    @property
    def known_entity_words(self) -> set[str]:
        """Capitalised single words that legitimately appear in entity names.

        A generated quest that capitalises a word outside this vocabulary (and
        outside ordinary English) is suspected of hallucinating an entity.
        """
        words: set[str] = set()
        for name in self._all_names():
            for word in name.replace("'", " ").split():
                if word[:1].isupper():
                    words.add(word)
        return words

    def check_cross_references(self) -> list[str]:
        """Return a list of broken cross-reference errors (empty = healthy)."""
        errors = []
        for npc in self.npcs:
            if npc["location_id"] not in self._locations:
                errors.append(f"npc {npc['id']} has unknown location_id {npc['location_id']}")
            if npc.get("faction_id") and npc["faction_id"] not in self._factions:
                errors.append(f"npc {npc['id']} has unknown faction_id {npc['faction_id']}")
        for item in self.items:
            if item["location_id"] not in self._locations:
                errors.append(f"item {item['id']} has unknown location_id {item['location_id']}")
        for faction in self.factions:
            if faction["hq_location_id"] not in self._locations:
                errors.append(f"faction {faction['id']} has unknown hq_location_id")
        for creature in self.creatures:
            if creature["haunts"] not in self._locations:
                errors.append(f"creature {creature['id']} haunts unknown location")
        return errors
