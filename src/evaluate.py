"""Automated evaluation metrics for the three-condition experiment.

Computes the four metrics from proposal Table 3:
    - entity validity rate        (H2)
    - structural completeness     (H1)
    - retry cost                  (H2)
    - novelty                     (H3)

Input: results/raw/condition_{a,b,c}.jsonl written by src/generate.py,
plus the training split for the novelty comparison. Output: a printed
markdown table and results/metrics/metrics.csv.

Run from the repository root:
    python -m src.evaluate --results results/raw --train data/generated/train.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .validator import find_unknown_entities, quest_to_text
from .world import QUEST_FIELDS, World


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------- per-record helpers (also used by tests and the app) ----------

def is_structurally_complete(quest: dict | None) -> bool:
    if not quest:
        return False
    return all(quest.get(f) and len(quest[f].split()) >= 2 for f in QUEST_FIELDS)


def is_entity_valid(quest: dict | None, world: World) -> bool:
    """True when the giver is a known NPC and no hallucinated names appear.

    Uses the validator's heuristic scan; see src/validator.py for tuning.
    """
    if not quest:
        return False
    return quest.get("giver", "").strip() in world.npc_names and not find_unknown_entities(quest, world)


# ---------- novelty ----------

def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def levenshtein(a: str, b: str) -> int:
    """Classic dynamic-programming edit distance."""
    if a == b:
        return 0
    if not a or not b:
        return len(a) + len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalised_edit_distance(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def novelty_metrics(quest_texts: list[str], train_texts: list[str],
                    ngram_n: int = 8, near_duplicate_threshold: float = 0.25) -> dict:
    """Near-duplicates (normalised edit distance) and n-gram overlap vs training data."""
    train_ngrams: set[tuple[str, ...]] = set()
    for t in train_texts:
        train_ngrams |= ngrams(t, ngram_n)

    near_duplicates = 0
    overlap_rates = []
    for text in quest_texts:
        if any(normalised_edit_distance(text, t) < near_duplicate_threshold for t in train_texts):
            near_duplicates += 1
        grams = ngrams(text, ngram_n)
        if grams:
            overlap_rates.append(len(grams & train_ngrams) / len(grams))

    n = len(quest_texts) or 1
    return {
        "near_duplicates": near_duplicates,
        "near_duplicate_rate": near_duplicates / n,
        "ngram_overlap": sum(overlap_rates) / len(overlap_rates) if overlap_rates else 0.0,
    }


# ---------- condition-level report ----------

def evaluate_condition(rows: list[dict], world: World, train_texts: list[str]) -> dict:
    quests = [r.get("quest") for r in rows]
    n = len(rows) or 1
    return {
        "n": len(rows),
        "structural_completeness": sum(is_structurally_complete(q) for q in quests) / n,
        "entity_validity": sum(is_entity_valid(q, world) for q in quests) / n,
        "retry_cost": sum(r.get("attempts", 1) for r in rows) / n,
        **novelty_metrics([quest_to_text(q) for q in quests if q], train_texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate QuestForge generation results")
    parser.add_argument("--results", default="results/raw")
    parser.add_argument("--train", default="data/generated/train.jsonl")
    parser.add_argument("--world", default="data/world.json")
    parser.add_argument("--out", default="results/metrics")
    args = parser.parse_args()

    world = World.load(args.world)
    train_rows = load_jsonl(Path(args.train))
    train_texts = [quest_to_text(r) for r in train_rows]

    results_dir = Path(args.results)
    metrics: dict[str, dict] = {}
    for condition in ("a", "b", "c"):
        path = results_dir / f"condition_{condition}.jsonl"
        if path.exists():
            metrics[condition.upper()] = evaluate_condition(load_jsonl(path), world, train_texts)

    if not metrics:
        raise SystemExit(f"No condition_*.jsonl files found in {results_dir}; "
                          "run src/generate.py first.")

    # Print a markdown table.
    header = ["Condition", "N", "Structural", "Entity valid", "Retry cost",
              "Near-dup rate", "8-gram overlap"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for cond, m in metrics.items():
        print(f"| {cond} | {m['n']} | {m['structural_completeness']:.2f} | "
              f"{m['entity_validity']:.2f} | {m['retry_cost']:.2f} | "
              f"{m['near_duplicate_rate']:.2f} | {m['ngram_overlap']:.2f} |")

    # Write CSV for the portfolio.
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for cond, m in metrics.items():
            writer.writerow([cond, m["n"], f"{m['structural_completeness']:.4f}",
                             f"{m['entity_validity']:.4f}", f"{m['retry_cost']:.4f}",
                             f"{m['near_duplicate_rate']:.4f}", f"{m['ngram_overlap']:.4f}"])
    print(f"\nWritten: {out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
