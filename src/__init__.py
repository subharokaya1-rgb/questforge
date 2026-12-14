"""QuestForge: constrained quest generation via fine-tuned GPT-2.

Modules:
    world       - JSON world model loader and lookups
    synthesiser - template instantiation into the synthetic dataset
    train       - GPT-2 fine-tuning (needs torch + transformers)
    generate    - three-condition generation experiment (needs torch)
    validator   - structural + entity validation, rejection sampling
    evaluate    - automated metrics for the portfolio
"""
