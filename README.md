# CLIP-Based Projector — How Multimodal LLMs See Images

An interactive, runnable explanation of what happens between a vision encoder and a language model. Built as a learning tool — each step has code you can run.

## What you'll learn

- **Step 1**: What CLIP's vision encoder actually outputs (257 tokens × 768 dimensions)
- **Step 2**: Why those embeddings can't go directly into an LLM (dimensionality mismatch)
- **Step 3**: The projector — a ~3M-parameter linear layer that bridges the gap
- **Step 4**: How the LLM's attention "looks at" visual tokens to answer visual questions
- **Step 5**: Live test with a real multimodal LLM (Gemma 4 12B via Ollama)

## The key insight

A CLIP-based projector is literally just:

```python
projected = clip_embeddings @ W.T + bias  # 768-dim → 3840-dim
```

It's the cheapest possible way to give a 12B-parameter LLM vision:
- **Freeze** the LLM (12B params — too expensive to retrain)
- **Freeze** CLIP (vision already works great)
- **Train only** the projector (~2.9M params — dirt cheap)

This is the architecture behind LLaVA, Gemma 4, Qwen-VL, Phi-3-Vision, GPT-4V, and essentially every open multimodal model.

## Quick start

```bash
# Non-interactive (see everything at once)
python3 explain.py --all

# Interactive (step through with Enter)
python3 explain.py
```

Requirements: `numpy`, `pillow`, `requests` (for the live Gemma 4 test)
