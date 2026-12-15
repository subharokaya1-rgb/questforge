# QuestForge

**Constrained quest generation via fine-tuned GPT-2** — a portfolio project for
FGCT6020 *Artificial Intelligence and Creativity* (University for the Creative Arts).

> **Research question:** How do fine-tuning and world-model constraint affect the
> validity, coherence and novelty of generated game quests?

QuestForge fine-tunes GPT-2 (124M parameters) on synthetic quests instantiated from
a hand-authored JSON world model, then compares three generation conditions:

| Condition | Model | Constraint |
| --- | --- | --- |
| A | Base GPT-2 | none (baseline) |
| B | Fine-tuned GPT-2 | none |
| C | Fine-tuned GPT-2 | validator + rejection sampling (max 5 retries) |

"Constraint" here means generate-then-validate: Condition C samples freely and
regenerates any quest the validator rejects. It is not token-level constrained
decoding.

Evaluation combines four automated metrics (entity validity, structural
completeness, retry cost, novelty) with a blind human rating study. Total budget:
£0 — free Colab GPU for training, CPU laptop for everything else.

## Links

- Code: https://github.com/subharokaya1-rgb/questforge
- Demo (Hugging Face Spaces): [add link]
- Fine-tuned model (Hugging Face Hub): [add link]

## Results

All 150 generations, the metrics table and the training log are in `results/`.

| Condition | Structural | Entity valid (validator) | Strictly valid (audit) | Retry cost | Near-dup rate | 8-gram overlap |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.00 | 0.00 | – | 1.00 | 0.00* | 0.00* |
| B | 1.00 | 0.88 | 0.44 | 1.00 | 0.70 | 0.63 |
| C | 1.00 | 1.00 | 0.46 | 1.14 | 0.72 | 0.65 |

\* Condition A never produced quest-format text, so its novelty scores are not meaningful.

- Fine-tuning taught the five-field format completely (H1 supported).
- Rejection sampling raised validator-passing quests from 88% to 100% at a mean of
  1.14 attempts, which matches 1 / 0.88 (H2 supported by the validator's measure).
- The validator checks capitalised words, not relations. A stricter audit against
  the synthesiser's own world rules (`src/strict_audit.py`) finds only 44% (B) and
  46% (C) of quests fully consistent: misplaced creatures, items taken from the
  wrong place, places used as items and blended names such as "Frost Core".
  All 544 training quests pass the same audit.
- High near-duplicate and n-gram overlap rates show strong template memorisation
  (H3). Quests that mix fields from different templates are strictly valid only
  14 of 38 times, against 8 of 12 for quests that follow one template.
- Training: 3 epochs, 138 steps, batch size 8, learning rate 5e-5, seed 42; about
  78 seconds on a free Colab T4. Validation loss 0.654 -> 0.424 -> 0.376.

## Human rating study

Ten classmates rated 12 anonymised quests (8 generated, 4 written by the author)
for coherence, world fit and appeal on 1-5 scales, with a world guide to refer
to. Participants gave verbal consent before receiving the form; no names or
emails were collected, and only averages are published
(`survey/survey_per_quest_provisional.csv`; the form closes 17 December 12:00 GMT).
Provisional results: raters did not detect world-model errors (quests the
validator rejected scored highest on world fit), generated quests were rated
more appealing than the author's (3.58 vs 3.00), and agreement between raters was
low (Kendall's W 0.09-0.16).

## Project structure

```
questforge/
├── data/
│   ├── world.json            # world model (13 locations, 10 NPCs, 12 items,
│   │                         #   5 factions, 12 creatures - proposal targets met)
│   ├── templates.json        # 19 quest templates across all six archetypes
│   └── generated/            # dataset: 681 quests, 544/68/69 train/val/test
├── src/
│   ├── world.py              # world model loader and lookups
│   ├── synthesiser.py        # template instantiation -> train/val/test JSONL
│   ├── train.py              # GPT-2 fine-tuning (torch + transformers)
│   ├── generate.py           # three-condition generation experiment
│   ├── validator.py          # structural + entity validation, rejection sampling
│   ├── evaluate.py           # automated metrics
│   └── strict_audit.py       # relational audit against the world rules
├── app/
│   └── app.py                # Gradio demo (deploys to Hugging Face Spaces)
├── notebooks/
│   └── QuestForge_Training.ipynb   # Colab training notebook (T4 GPU)
├── tests/                    # pytest suite (data pipeline needs no torch)
├── survey/                   # rating study design, analysis script, averaged results
├── results/
│   ├── raw/                  # 50 generated quests per condition (A, B, C)
│   ├── metrics/              # metrics.csv
│   ├── audit/                # strict_audit.csv, one row per B and C quest
│   └── training/             # train_log.jsonl, trainer_state.json
└── scripts/                  # repo utilities (notebook builder)
```

## Getting started (VS Code)

1. Open this folder in VS Code and install the **Python** extension.
2. Create and activate a virtual environment:

   ```bash
   # macOS / Linux
   python3 -m venv .venv && source .venv/bin/activate

   # Windows PowerShell
   python -m venv .venv && .venv\Scripts\Activate.ps1
   ```

   VS Code will offer to select `.venv` as the interpreter — accept.

3. Install dependencies and run the tests:

   ```bash
   pip install -r requirements.txt
   pytest
   ```

   The test suite covers the whole data pipeline (world, synthesiser, validator,
   metrics) and needs no GPU or model download.

## Pipeline

Run everything from the repository root.

```bash
# 1. Synthesise the dataset (681 quests from the current world + templates)
python -m src.synthesiser --world data/world.json --templates data/templates.json \
    --out data/generated --seed 42

# 2. Fine-tune GPT-2 (locally slow on CPU - use the Colab notebook instead)
python -m src.train --data data/generated --out checkpoints/gpt2-questforge \
    --epochs 3 --batch-size 8 --lr 5e-5 --seed 42

# 3. Generate quests for each condition (~50 each, fixed seeds)
python -m src.generate --condition A --n 50 --seed 42 --out results/raw
python -m src.generate --condition B --model checkpoints/gpt2-questforge/final \
    --n 50 --seed 42 --out results/raw
python -m src.generate --condition C --model checkpoints/gpt2-questforge/final \
    --n 50 --seed 42 --out results/raw

# 4. Compute the metrics table
python -m src.evaluate --results results/raw --train data/generated/train.jsonl

# 5. Strict relational audit
python src/strict_audit.py data/world.json data/templates.json \
    data/generated/train.jsonl results/raw/condition_b.jsonl \
    results/raw/condition_c.jsonl --csv results/audit/strict_audit.csv

# 6. Interactive demo
python app/app.py
```

Training belongs in `notebooks/QuestForge_Training.ipynb` on Google Colab
(Runtime -> T4 GPU): checkpoints save to Google Drive and survive session limits.
The notebook also shows how to publish the model to the Hugging Face Hub.

## Status against the proposal

Data targets from the proposal (sections 6.2-6.3) are met:

- [x] world.json: 13 locations, 10 NPCs, 12 items, 5 factions, 12 creatures
- [x] templates.json: 19 templates across all six archetypes
      (fetch, escort, investigate, deliver, defeat, mystery)
- [x] Dataset reaches the 600-1,000 target: 681 quests
      (the test suite fails if the count leaves the range)
- [ ] Validator thresholds tuned on a pilot batch (risk register): not done;
      the strict audit was added after the main run instead
- [x] Fine-tuning, three-condition experiment and metrics
- [x] Human rating study (10 raters; final data after 17 December)
- [ ] Demo on Hugging Face Spaces and model on the Hub

Archetype mix for awareness (mystery 206, defeat 177, deliver 108, escort 108,
investigate 72, fetch 10): the fetch templates are deliberately narrow — only
herbalists and farmwives ask for herbs, and only two herbs exist — so a large
fetch share would need more herbs or more gatherable item types.

## Verification

- `pytest` — unit and integration tests for the data pipeline.
- `python src/strict_audit.py ...` on `data/generated/train.jsonl` should report
  544/544 strictly valid, which checks the audit itself.
- Development happened in Google Drive and Colab; the code was published here as a
  snapshot on 14 December 2026, and later additions are separate commits.
