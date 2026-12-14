"""Fine-tune GPT-2 (124M) as a causal language model on the synthetic quests.

Full fine-tune (not LoRA): at 124M parameters it is simpler, cheap and well
documented (proposal section 6.4). Expected to converge in roughly three
epochs; 15-60 minutes on a free Google Colab T4 GPU.

Run locally (slow on CPU) or in notebooks/QuestForge_Training.ipynb (Colab):
    python -m src.train --data data/generated --out checkpoints/gpt2-questforge \
        --epochs 3 --batch-size 8 --lr 5e-5 --seed 42

The final model is saved to <out>/final together with the tokenizer, and the
Trainer's log history (loss curves for the portfolio) to <out>/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .synthesiser import quest_to_text


class QuestDataset(Dataset):
    """Concatenates the tokenised quests (+ EOS) and chunks them into blocks."""

    def __init__(self, texts: list[str], tokenizer, block_size: int = 128):
        ids: list[int] = []
        for text in texts:
            ids.extend(tokenizer.encode(text) + [tokenizer.eos_token_id])
        if len(ids) <= block_size:
            raise ValueError(
                f"Dataset too small ({len(ids)} tokens) for block_size {block_size}; "
                "expand the world model and templates first (proposal section 6.3)."
            )
        self.blocks = [
            ids[i:i + block_size]
            for i in range(0, len(ids) - block_size + 1, block_size)
        ]

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int) -> dict:
        block = self.blocks[i]
        return {"input_ids": block, "labels": list(block)}


def load_texts(data_dir: Path, splits: tuple[str, ...] = ("train", "val")) -> dict[str, list[str]]:
    """Load JSONL splits and render each quest into the canonical text format."""
    texts: dict[str, list[str]] = {}
    for split in splits:
        path = data_dir / f"{split}.jsonl"
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        texts[split] = [quest_to_text(r) for r in rows]
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 on synthetic quests")
    parser.add_argument("--data", default="data/generated")
    parser.add_argument("--base-model", default="gpt2")
    parser.add_argument("--out", default="checkpoints/gpt2-questforge")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = load_texts(Path(args.data))
    train_ds = QuestDataset(texts["train"], tokenizer, args.block_size)
    eval_ds = QuestDataset(texts["val"], tokenizer, args.block_size)
    print(f"Blocks: train={len(train_ds)} val={len(eval_ds)}")

    out_dir = Path(args.out)
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=args.logging_steps,
        seed=args.seed,
        report_to="none",
        save_safetensors=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )
    trainer.train()

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    with open(out_dir / "train_log.jsonl", "w", encoding="utf-8") as f:
        for entry in trainer.state.log_history:
            f.write(json.dumps(entry) + "\n")

    print(f"Model saved to {final_dir}")
    print(f"Device used: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("Loss log written to", out_dir / "train_log.jsonl")


if __name__ == "__main__":
    main()
