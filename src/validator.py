"""Rule-based quest validator: structural completeness + entity validity.

The validator is deliberately rule-based rather than learned, so that the
constraint mechanism stays inspectable and its cost (rejection retries)
stays measurable - see proposal section 6.5.

A quest is VALID when:
  1. Structural: all five fields (title, giver, goal, obstacle, reward) are
     present as "Field: value" lines and non-trivially filled.
  2. Entity validity: the giver field names a known NPC exactly, and the
     goal/obstacle/reward fields contain no capitalised words outside the
     world's entity vocabulary and ordinary English (hallucination check).

Unknown-entity thresholds are heuristics: tune them on the pilot batch
before the main run (proposal risk register, "validator too strict").
"""
from __future__ import annotations

import re

from .world import QUEST_FIELDS, World

# Capitalised words that appear in ordinary quest prose but are not entities.
# Extend this list if the pilot batch shows false positives.
ENGLISH_WORDS = {
    "A", "An", "And", "Are", "At", "Be", "Before", "But", "Can", "Carry",
    "Chart", "Collect", "Could", "Discover", "Do", "Does", "Every", "Find",
    "For", "Free", "Gather", "Gold", "Has", "Have", "He", "Her", "His",
    "How", "I", "If", "In", "Is", "It", "Its", "May", "My", "No", "None",
    "Not", "Of", "On", "One", "Or", "Our", "Out", "Over", "Report", "Slay",
    "So", "Some", "Search", "The", "Their", "Them", "They", "This", "To",
    "Two", "Under", "Was", "We", "What", "When", "Where", "Which", "Who",
    "Why", "Will", "With", "Without", "You", "Your",
}

_FIELD_PATTERNS = {
    field: re.compile(rf"^\s*{field}\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
    for field in QUEST_FIELDS
}


def quest_to_text(quest: dict) -> str:
    """Render a five-field quest into the canonical training format."""
    body = "\n".join(f"{field.capitalize()}: {quest.get(field, '')}" for field in QUEST_FIELDS)
    return f"### QUEST ###\n{body}\n### END ###"


def text_to_quest(text: str) -> dict | None:
    """Parse generated text back into a five-field quest.

    Returns None (or a partial dict) when field labels are missing; the
    structural check then fails. Values are single lines by design: the
    training format is line-based.
    """
    quest: dict = {}
    for field in QUEST_FIELDS:
        m = _FIELD_PATTERNS[field].search(text)
        if m:
            quest[field] = m.group(1).strip()
    return quest if quest else None


def structural_report(quest: dict | None) -> dict:
    """Check that all five fields exist and are non-trivially filled."""
    if not quest:
        return {"ok": False, "missing": list(QUEST_FIELDS), "empty": []}
    missing = [f for f in QUEST_FIELDS if f not in quest]
    empty = [f for f in QUEST_FIELDS if f in quest and not quest[f].strip()]
    too_short = [
        f for f in QUEST_FIELDS
        if f in quest and quest[f].strip() and len(quest[f].split()) < 2
    ]
    return {"ok": not missing and not empty and not too_short,
            "missing": missing, "empty": empty, "too_short": too_short}


def _clean_token(word: str) -> str:
    """Strip surrounding punctuation and English possessive 's."""
    clean = word.strip(".,;:'\"!?()[]")
    if clean.endswith("'s"):
        clean = clean[:-2]
    return clean


def find_unknown_entities(quest: dict, world: World) -> list[str]:
    """Detect hallucinated entities in goal/obstacle/reward text.

    Scans for capitalised, non-sentence-initial words that are neither part
    of a known entity name (including simple plurals) nor ordinary English.
    The giver field is checked separately (it must name an NPC exactly).
    """
    unknown: list[str] = []
    known = world.known_entity_words
    known |= {word + "s" for word in known}  # "Marsh Hag" -> "Marsh Hags"
    known |= ENGLISH_WORDS
    for field in ("goal", "obstacle", "reward"):
        text = quest.get(field, "")
        # Split into sentences; skip the first word of each sentence.
        for sentence in re.split(r"[.!?]\s*", text):
            words = sentence.split()
            for word in words[1:]:
                clean = _clean_token(word)
                if clean[:1].isupper() and clean not in known and clean not in unknown:
                    unknown.append(clean)
    return unknown


def entity_report(quest: dict, world: World) -> dict:
    """Check the giver is a known NPC and no hallucinated names appear."""
    giver = (quest.get("giver") or "").strip()
    giver_ok = giver in world.npc_names
    unknown = find_unknown_entities(quest, world)
    return {"ok": giver_ok and not unknown, "giver_ok": giver_ok, "unknown_entities": unknown}


def validate_quest(text: str, world: World) -> dict:
    """Full validation report for one piece of generated quest text."""
    quest = text_to_quest(text)
    structure = structural_report(quest)
    entity = entity_report(quest, world) if quest else {"ok": False, "giver_ok": False, "unknown_entities": []}
    return {
        "valid": bool(structure["ok"] and entity["ok"]),
        "quest": quest,
        "structural_ok": structure["ok"],
        "entity_ok": entity["ok"],
        "details": {"structure": structure, "entity": entity},
    }


def rejection_sample(sample_fn, world: World, max_retries: int = 5):
    """Generate quests until one validates, retrying at most max_retries times.

    sample_fn() must return one piece of generated quest text.
    Returns (text, attempts, report). If nothing validates, the last sample
    is returned with its failing report - the failure itself is data.
    """
    report = None
    text = None
    for attempts in range(1, max_retries + 1):
        text = sample_fn()
        report = validate_quest(text, world)
        if report["valid"]:
            return text, attempts, report
    return text, max_retries, report
