"""Build the Colab training notebook (notebooks/QuestForge_Training.ipynb).

Run from the repository root:
    python scripts/make_notebook.py
"""
import json
from pathlib import Path

NB = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# QuestForge - GPT-2 Fine-Tuning (Google Colab)\n",
                "\n",
                "Fine-tunes GPT-2 (124M) on the synthetic quest dataset.\n",
                "\n",
                "**Before running:** Runtime -> Change runtime type -> **T4 GPU** (free tier).\n",
                "A run takes roughly 15-60 minutes; checkpoints save to Google Drive so an\n",
                "interrupted session can resume.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Install dependencies (quiet).\n",
                "%pip install -q torch transformers accelerate numpy\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Option 1: clone your GitHub repository.\n",
                "# !git clone https://github.com/<your-username>/questforge.git\n",
                "# %cd questforge\n",
                "\n",
                "# Option 2: upload the questforge folder via the Files sidebar, then:\n",
                "%cd /content/questforge\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Mount Google Drive for checkpoints (survives session limits).\n",
                "from google.colab import drive\n",
                "drive.mount('/content/drive')\n",
                "\n",
                "import shutil, os\n",
                "CKPT = '/content/drive/MyDrive/questforge'\n",
                "os.makedirs(CKPT, exist_ok=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Sanity check the dataset is present and healthy.\n",
                "!python -m pytest -q\n",
                "!python -m src.synthesiser --world data/world.json \\\n",
                "    --templates data/templates.json --out data/generated --seed 42\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Fine-tune. All hyperparameters are logged (proposal section 6.4):\n",
                "# ~3 epochs, batch 8-16, lr ~5e-5, fixed seed.\n",
                "!python -m src.train --data data/generated \\\n",
                "    --out {CKPT}/gpt2-questforge \\\n",
                "    --epochs 3 --batch-size 8 --lr 5e-5 --seed 42\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Quick sample from the fine-tuned model.\n",
                "from transformers import AutoModelForCausalLM, AutoTokenizer\n",
                "import torch\n",
                "\n",
                "model = AutoModelForCausalLM.from_pretrained(f'{CKPT}/gpt2-questforge/final')\n",
                "tok = AutoTokenizer.from_pretrained(f'{CKPT}/gpt2-questforge/final')\n",
                "inputs = tok('### QUEST ###\\nTitle:', return_tensors='pt')\n",
                "out = model.generate(**inputs, max_new_tokens=120, do_sample=True,\n",
                "                     temperature=0.9, top_p=0.9, pad_token_id=tok.eos_token_id)\n",
                "print(tok.decode(out[0], skip_special_tokens=True))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Publishing the checkpoint\n",
                "\n",
                "Optional: push the final model to the Hugging Face Hub so the Gradio demo\n",
                "(Hugging Face Spaces) and the marker load the same model.\n",
                "\n",
                "```python\n",
                "from huggingface_hub import login\n",
                "login()  # paste your HF token\n",
                "model.push_to_hub('<your-username>/gpt2-questforge')\n",
                "tok.push_to_hub('<your-username>/gpt2-questforge')\n",
                "```\n",
                "\n",
                "Download `train_log.jsonl` from the Drive checkpoint folder afterwards - it\n",
                "holds the loss curves for the portfolio.\n",
            ],
        },
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks" / "QuestForge_Training.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(NB, indent=1), encoding="utf-8")
    print("Notebook written:", out)
