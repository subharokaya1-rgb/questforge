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

Evaluation combines four automated metrics (entity validity, structural
completeness, retry cost, novelty) with a blind human rating study. Total budget:
£0 — free Colab GPU for training, CPU laptop for everything else.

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
│   └── evaluate.py           # automated metrics
├── app/
│   └── app.py                # Gradio demo (deploys to Hugging Face Spaces)
├── notebooks/
│   └── QuestForge_Training.ipynb   # Colab training notebook (T4 GPU)
├── tests/                    # pytest suite (data pipeline needs no torch)
├── survey/                   # blind rating study materials (launch 16 Dec)
├── results/                  # generated quests + metrics (evidence for the portfolio)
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

# 5. Interactive demo
python app/app.py
```

Training belongs in `notebooks/QuestForge_Training.ipynb` on Google Colab
(Runtime -> T4 GPU): checkpoints save to Google Drive and survive session limits.
The notebook also shows how to publish the model to the Hugging Face Hub.

## Before the training run (status)

Data targets from the proposal (sections 6.2-6.3) are met:

- [x] world.json: 13 locations, 10 NPCs, 12 items, 5 factions, 12 creatures
- [x] templates.json: 19 templates across all six archetypes
      (fetch, escort, investigate, deliver, defeat, mystery)
- [x] Dataset reaches the 600-1,000 target: 681 quests
      (the test suite fails if the count leaves the range)
- [ ] Validator thresholds tuned on a pilot batch (risk register)

Archetype mix for awareness (mystery 206, defeat 177, deliver 108, escort 108,
investigate 72, fetch 10): the fetch templates are deliberately narrow — only
herbalists and farmwives ask for herbs, and only two herbs exist — so a large
fetch share would need more herbs or more gatherable item types.

## Verification

- `pytest` — unit and integration tests for the data pipeline.
- Commit history doubles as iteration evidence: commit after each pipeline stage,
  with descriptive messages.
