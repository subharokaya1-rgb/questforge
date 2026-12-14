"""Template-based quest synthesiser.

Instantiates quest templates over VALID combinations of world entities and
renders each quest into the five-field record used everywhere in QuestForge
(title, giver, goal, obstacle, reward), then writes 80/10/10 train/val/test
JSONL splits.

Only valid combinations are instantiated (e.g. a fetch-herbs quest needs a
creature haunting the herb's location), so the synthetic dataset is
internally consistent by construction - see proposal section 6.3.

Run from the repository root:
    python -m src.synthesiser --world data/world.json --templates data/templates.json \
        --out data/generated --seed 42
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from .validator import quest_to_text
from .world import QUEST_FIELDS, World

BASE_SLOT_KINDS = {"npc", "item", "creature", "location", "faction"}


def _candidates(spec: dict, world: World) -> list[dict]:
    """Enumerate world entities that satisfy a base slot spec."""
    kind = spec["kind"]
    if kind == "npc":
        pool = list(world.npcs)
        if "role" in spec:
            pool = [n for n in pool if n["role"] == spec["role"]]
        if "role_any" in spec:
            pool = [n for n in pool if n["role"] in spec["role_any"]]
        if "faction_id" in spec:
            pool = [n for n in pool if n.get("faction_id") == spec["faction_id"]]
        if "location_id" in spec:
            pool = [n for n in pool if n["location_id"] == spec["location_id"]]
        return pool
    if kind == "item":
        pool = list(world.items)
        if "id" in spec:
            pool = [i for i in pool if i["id"] == spec["id"]]
        if "ids" in spec:
            pool = [i for i in pool if i["id"] in spec["ids"]]
        if "item_type" in spec:
            pool = [i for i in pool if i["type"] == spec["item_type"]]
        if "item_type_any" in spec:
            pool = [i for i in pool if i["type"] in spec["item_type_any"]]
        return pool
    if kind == "creature":
        pool = list(world.creatures)
        if "threat" in spec:
            pool = [c for c in pool if c["threat"] == spec["threat"]]
        if "threat_any" in spec:
            pool = [c for c in pool if c["threat"] in spec["threat_any"]]
        return pool
    if kind == "location":
        pool = list(world.locations)
        if spec.get("with_creature"):
            pool = [l for l in pool if world.creatures_at(l["id"])]
        return pool
    if kind == "faction":
        return list(world.factions)
    raise ValueError(f"unsupported base slot kind: {kind}")


def _location_of_entity(world: World, entity: dict) -> dict | None:
    """Where an item lives, or where an NPC is found."""
    if world.item(entity["id"]):
        return world.location_of_item(entity["id"])
    if world.npc(entity["id"]):
        return world.location_of_npc(entity["id"])
    return None


def _render(template: dict, resolved: dict, rng: random.Random) -> dict:
    """Fill a template's text fields with entity names and sampled numbers.

    The quest's "giver" field is the name of the NPC bound to the giver slot
    (templates reference it via {giver} but have no giver text line).
    """
    ctx = {name: entity["name"] for name, entity in resolved.items()}
    for rng_name, (lo, hi) in template.get("ranges", {}).items():
        ctx[rng_name] = rng.randint(lo, hi)
    quest = {"giver": ctx["giver"]}
    for field in ("title", "goal", "obstacle", "reward"):
        quest[field] = template[field].format(**ctx)
    quest["template_id"] = template["id"]
    quest["archetype"] = template["archetype"]
    return quest


def instantiate_template(template: dict, world: World, rng: random.Random) -> list[dict]:
    """All quests a template yields over valid combinations of its slots."""
    slots = template["slots"]
    base_names = [n for n, s in slots.items() if s["kind"] in BASE_SLOT_KINDS]
    derived_names = [n for n, s in slots.items() if s["kind"] not in BASE_SLOT_KINDS]
    pools = [_candidates(slots[n], world) for n in base_names]
    if any(not p for p in pools):
        return []

    quests: list[dict] = []
    for combo in itertools.product(*pools):
        resolved = dict(zip(base_names, combo))

        # Base-slot constraints (e.g. destination NPC must differ from giver).
        if any(
            slots[n].get("not_same_as")
            and resolved[slots[n]["not_same_as"]]["id"] == resolved[n]["id"]
            for n in base_names
        ):
            continue

        # Derived slots resolve from already-bound entities; an unresolvable
        # slot (no creature haunts the location, etc.) invalidates the combo.
        ok = True
        for n in derived_names:
            spec = slots[n]
            if spec["kind"] == "location_of":
                loc = _location_of_entity(world, resolved[spec["of"]])
                if loc is None:
                    ok = False
                    break
                resolved[n] = loc
            elif spec["kind"] == "haunt_of":
                loc = world.haunt_of(resolved[spec["of"]]["id"])
                if loc is None:
                    ok = False
                    break
                resolved[n] = loc
            elif spec["kind"] == "creature_at":
                haunting = world.creatures_at(resolved[spec["of"]]["id"])
                if not haunting:
                    ok = False
                    break
                resolved[n] = rng.choice(haunting)
            elif spec["kind"] == "hq_of":
                faction = resolved[spec["of"]]
                loc = world.location(faction["hq_location_id"])
                if loc is None:
                    ok = False
                    break
                resolved[n] = loc
            else:
                raise ValueError(f"unsupported derived slot kind: {spec['kind']}")
        if not ok:
            continue

        quests.append(_render(template, resolved, rng))
    return quests


def build_dataset(world: World, templates: list[dict], rng: random.Random) -> list[dict]:
    """Instantiate every template, then drop exact duplicates.

    Enumeration renders each slot combination exactly once, so true duplicates
    cannot arise; the full five-field key is a safety net that still keeps
    quests differing only by giver or reward.
    """
    quests: list[dict] = []
    seen: set[tuple] = set()
    for template in templates:
        for quest in instantiate_template(template, world, rng):
            key = tuple(quest[field] for field in QUEST_FIELDS)
            if key not in seen:
                seen.add(key)
                quests.append(quest)
    return quests


def write_splits(quests: list[dict], out_dir: Path, rng: random.Random,
                 train_frac: float = 0.8, val_frac: float = 0.1) -> dict:
    """Shuffle and write train/val/test JSONL splits; returns the sizes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(quests)
    idx = list(range(n))
    rng.shuffle(idx)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    if n >= 3 and (n_val < 1 or n - n_train - n_val < 1):
        n_val = 1  # guarantee at least one val and one test example
    n_test = n - n_train - n_val
    if n >= 3 and n_test < 1:
        n_test = 1
        n_train = n - n_val - n_test

    splits = {
        "train": [quests[i] for i in idx[:n_train]],
        "val": [quests[i] for i in idx[n_train:n_train + n_val]],
        "test": [quests[i] for i in idx[n_train + n_val:]],
    }
    for name, rows in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {name: len(rows) for name, rows in splits.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesise the QuestForge training dataset")
    parser.add_argument("--world", default="data/world.json")
    parser.add_argument("--templates", default="data/templates.json")
    parser.add_argument("--out", default="data/generated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-min", type=int, default=600,
                        help="warn if the dataset is below this size (proposal target 600-1000)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    world = World.load(args.world)
    with open(args.templates, encoding="utf-8") as f:
        templates = json.load(f)["templates"]

    quests = build_dataset(world, templates, rng)
    sizes = write_splits(quests, Path(args.out), rng)

    print(f"World: {world.name}")
    print(f"Templates: {len(templates)}  ->  quests: {len(quests)}")
    for arch, count in Counter(q["archetype"] for q in quests).most_common():
        print(f"  {arch:<12} {count}")
    print(f"Splits: {sizes}")
    if quests:
        print("\nSample quest:")
        print(quest_to_text(quests[0]))
    if len(quests) < args.target_min:
        print(f"\nWARNING: dataset below target ({len(quests)} < {args.target_min}). "
              "Expand the world model and templates before the training run "
              "(proposal section 6.2-6.3: 12-15 locations, 8-10 NPCs, 10-12 items, "
              "5-6 factions, 15-20 templates).")


if __name__ == "__main__":
    main()
