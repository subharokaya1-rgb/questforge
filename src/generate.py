"""Generate quests under the three experimental conditions (proposal 6.6).

    A - base GPT-2, unconstrained (baseline)
    B - fine-tuned GPT-2, unconstrained
    C - fine-tuned GPT-2 + validator with rejection sampling (max 5 retries)

Conditions A and B still parse and validate every sample (single attempt) so
metrics are comparable across conditions; only condition C rejects and
regenerates. Each sample uses a fixed derived seed (seed + index) so the run
is reproducible.

Run from the repository root (one command per condition):
    python -m src.generate --condition A --n 50 --seed 42 --out results/raw
    python -m src.generate --condition B --model checkpoints/gpt2-questforge/final \
        --n 50 --seed 42 --out results/raw
    python -m src.generate --condition C --model checkpoints/gpt2-questforge/final \
        --n 50 --seed 42 --out results/raw
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .validator import rejection_sample, validate_quest
from .world import World

PROMPT = "### QUEST ###\nTitle:"
GENERATION_KWARGS = {
    "max_new_tokens": 120,
    "do_sample": True,
    "temperature": 0.9,
    "top_k": 50,
    "top_p": 0.9,
}


def load_model(path_or_name: str):
    """Load base ('gpt2') or fine-tuned model from a local checkpoint dir."""
    tokenizer = AutoTokenizer.from_pretrained(path_or_name)
    model = AutoModelForCausalLM.from_pretrained(path_or_name)
    model.eval()
    return model, tokenizer


def sample_quest(model, tokenizer) -> str:
    """One sampled completion of the quest prompt."""
    inputs = tokenizer(PROMPT, return_tensors="pt")
    output = model.generate(**inputs, pad_token_id=tokenizer.eos_token_id,
                            **GENERATION_KWARGS)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def generate_condition(condition: str, model_path: str, n: int, seed: int,
                       world: World, out_dir: Path) -> list[dict]:
    model, tokenizer = load_model(model_path)
    rows: list[dict] = []

    for i in range(n):
        set_seed(seed + i)  # derived seed: reproducible per sample index

        if condition == "C":
            # Constrained generation: reject and regenerate up to 5 times.
            text, attempts, report = rejection_sample(
                lambda: sample_quest(model, tokenizer), world, max_retries=5
            )
        else:
            text, attempts = sample_quest(model, tokenizer), 1
            report = validate_quest(text, world)

        rows.append({
            "index": i,
            "condition": condition,
            "attempts": attempts,
            "valid": report["valid"],
            "text": text,
            "quest": report["quest"],
            "structural_ok": report["structural_ok"],
            "entity_ok": report["entity_ok"],
        })
        if (i + 1) % 10 == 0:
            print(f"  {condition}: {i + 1}/{n} "
                  f"(valid so far: {sum(r['valid'] for r in rows)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"condition_{condition.lower()}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written: {out_path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate quests for one condition")
    parser.add_argument("--condition", choices=["A", "B", "C"], required=True)
    parser.add_argument("--model", default=None,
                        help="model path or hub id (default: gpt2 for A, "
                             "checkpoints/gpt2-questforge/final for B/C)")
    parser.add_argument("--world", default="data/world.json")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/raw")
    args = parser.parse_args()

    if args.model is None:
        args.model = "gpt2" if args.condition == "A" else "checkpoints/gpt2-questforge/final"

    world = World.load(args.world)
    print(f"Condition {args.condition}: model={args.model}, n={args.n}, seed={args.seed}")
    generate_condition(args.condition, args.model, args.n, args.seed, world, Path(args.out))


if __name__ == "__main__":
    main()
