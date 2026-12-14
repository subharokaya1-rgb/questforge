"""QuestForge interactive demonstration (Gradio).

Launches a small web UI for generating quests with the fine-tuned model,
with and without the validation layer - this is the demo deployed to
Hugging Face Spaces (proposal section 6.1 and objective 7).

Run from the repository root:
    python app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import gradio as gr  # noqa: E402

from src.validator import rejection_sample, validate_quest  # noqa: E402
from src.world import World  # noqa: E402

DEFAULT_MODEL = "checkpoints/gpt2-questforge/final"
WORLD_PATH = Path(__file__).resolve().parents[1] / "data" / "world.json"

# Loaded lazily on first generation so the UI starts instantly.
_state: dict = {"model": None, "tokenizer": None, "model_path": None}


def _get_model(model_path: str):
    if _state["model"] is None or _state["model_path"] != model_path:
        from src.generate import load_model
        _state["model"], _state["tokenizer"] = load_model(model_path)
        _state["model_path"] = model_path
    return _state["model"], _state["tokenizer"]


def _format_report(report: dict) -> str:
    if report is None:
        return "Generation failed."
    lines = [
        f"Structurally complete: {'YES' if report['structural_ok'] else 'NO'}",
        f"Entity validity: {'YES' if report['entity_ok'] else 'NO'}",
    ]
    unknown = report["details"]["entity"]["unknown_entities"]
    if unknown:
        lines.append(f"Unknown entities: {', '.join(unknown)}")
    return "\n".join(lines)


def generate_free(model_path: str) -> tuple[str, str]:
    """Condition B: fine-tuned model, no constraint."""
    try:
        from src.generate import sample_quest
        model, tokenizer = _get_model(model_path)
        text = sample_quest(model, tokenizer)
        report = validate_quest(text, World.load(WORLD_PATH))
        return text, _format_report(report)
    except Exception as exc:  # surface a readable error in the UI
        return f"(error: {exc})", ""


def generate_validated(model_path: str) -> tuple[str, str]:
    """Condition C: fine-tuned model + validator with rejection sampling."""
    try:
        from src.generate import sample_quest
        model, tokenizer = _get_model(model_path)
        world = World.load(WORLD_PATH)
        text, attempts, report = rejection_sample(
            lambda: sample_quest(model, tokenizer), world, max_retries=5
        )
        info = _format_report(report) + f"\nGeneration attempts: {attempts}"
        return text, info
    except Exception as exc:
        return f"(error: {exc})", ""


with gr.Blocks(title="QuestForge") as demo:
    gr.Markdown(
        "# QuestForge\n"
        "Constrained quest generation via fine-tuned GPT-2 - "
        "FGCT6020 Artificial Intelligence and Creativity."
    )
    model_path = gr.Textbox(label="Model path (local checkpoint)", value=DEFAULT_MODEL)
    with gr.Row():
        btn_free = gr.Button("Generate (condition B: unconstrained)")
        btn_valid = gr.Button("Generate (condition C: validated, max 5 retries)")
    quest_text = gr.Textbox(label="Generated quest", lines=10)
    validity = gr.Textbox(label="Validator report", lines=4)

    btn_free.click(generate_free, inputs=[model_path], outputs=[quest_text, validity])
    btn_valid.click(generate_validated, inputs=[model_path], outputs=[quest_text, validity])

if __name__ == "__main__":
    demo.launch()
