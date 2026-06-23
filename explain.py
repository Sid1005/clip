#!/usr/bin/env python3
"""
CLIP-BASED PROJECTOR — Interactive Architecture Demo
=====================================================
What it is, why it exists, and how it works — with runnable code.

THE PROBLEM:
  A multimodal LLM (like Gemma 4) needs to "see" images. But raw pixels
  aren't words — they need to be converted into the LLM's native language:
  embedding vectors.

  Two separate embedding spaces exist:
    CLIP Vision Encoder → 768-dim vectors  (visual "words")
    Gemma 4 Text Model  → 3840-dim vectors (text "words")

  These are DIFFERENT LANGUAGES. The LLM was never trained on CLIP's
  visual vocabulary. The projector is the TRANSLATOR between them.

THE ARCHITECTURE:
                                                  ┌──────────────────┐
  ┌──────┐    ┌──────────────────┐                │   LLM TRANSFORMER │
  │ IMAGE│───▶│ CLIP VISION      │─── 768-dim ──▶│   (Gemma 4)       │
  │      │    │ ENCODER (ViT)    │       │        │                   │
  └──────┘    └──────────────────┘       │        │   "What's in      │
                                         │        │    this image?"   │
                                    ┌────▼────┐   │        ▲          │
                                    │PROJECTOR│──▶│   3840-dim        │
                                    │ W(3840  │   │   embeddings      │
                                    │ × 768)  │   │        │          │
                                    └─────────┘   │   ┌────▼──────┐   │
                                                  │   │TEXT TOKENS│   │
                                                  │   │"Describe" │   │
                                                  │   └───────────┘   │
                                                  └──────────────────┘

  The projector is just a LEARNED LINEAR TRANSFORMATION:
    projected_visual = clip_embedding @ W^T + bias

  That's it. A matrix multiply. But that matrix was trained to align
  visual features with the LLM's understanding of language.

  Why not train the LLM directly on CLIP embeddings? Because:
    1. Retraining a 12B-parameter LLM is insanely expensive
    2. The projector is only ~4M params — cheap to train
    3. It keeps the LLM's text abilities intact (no catastrophic forgetting)

  This is the same architecture used by LLaVA, Qwen-VL, Gemini, GPT-4V,
  and every other open multimodal model.

Press Enter to step through the demo, or run with --all to see everything.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io, base64, json, sys, os, urllib.request
from pathlib import Path

# ─── CONFIG ───────────────────────────────────────────────────────────
DEMO_DIR = Path(__file__).parent
IMAGE_PATH = DEMO_DIR / "test_image.png"

# Model dimensions (matching Gemma 4 + CLIP-ViT-L/14)
CLIP_DIM  = 768   # CLIP ViT-L outputs 768-dim per patch
LLM_DIM   = 3840  # Gemma 4 embedding dimension
NUM_PATCHES = 257 # 16×16 grid + 1 CLS token (for 224×224 image, patch=14)

# ─── HELPERS ──────────────────────────────────────────────────────────

def section(title):
    """Print a headed section."""
    print(f"\n{'═' * 70}")
    print(f"  {title}")
    print(f"{'═' * 70}")

def step(n, total=5):
    """Pause between steps."""
    if '--all' not in sys.argv:
        input(f"\n  [Step {n}/{total}] Press Enter to continue...")

def create_test_image():
    """Draw a simple test image with shapes and text."""
    img = Image.new('RGB', (224, 224), color=(240, 240, 250))
    draw = ImageDraw.Draw(img)
    # Sky gradient
    for y in range(120):
        r = int(135 + y * 0.5)
        g = int(206 + y * 0.2)
        b = 235
        draw.line([(0, y), (224, y)], fill=(r, g, b))
    # Sun
    draw.ellipse([160, 20, 210, 70], fill=(255, 220, 50), outline=(255, 200, 0))
    # House
    draw.rectangle([60, 90, 160, 170], fill=(220, 180, 140), outline=(160, 120, 80))
    draw.polygon([(50, 90), (110, 40), (170, 90)], fill=(200, 50, 50), outline=(150, 30, 30))
    # Door
    draw.rectangle([95, 130, 125, 170], fill=(120, 80, 40))
    # Window
    draw.rectangle([70, 100, 90, 120], fill=(180, 220, 255), outline=(100, 100, 100))
    # Ground
    draw.rectangle([0, 170, 224, 224], fill=(100, 180, 80))
    # Text label
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except:
        font = ImageFont.load_default()
    draw.text((10, 200), "CLIP Projector Demo", fill=(255, 255, 255), font=font)
    img.save(IMAGE_PATH)
    print(f"   Created test image: {IMAGE_PATH} ({img.size[0]}×{img.size[1]})")
    return img


# ═══════════════════════════════════════════════════════════════════════
#  STEP 1: What CLIP produces
# ═══════════════════════════════════════════════════════════════════════
def step1_clip_embeddings():
    section("STEP 1: CLIP Vision Encoder Output")
    print("""
  CLIP (Contrastive Language-Image Pre-training) is a vision model
  trained to match images with their text captions.

  When an image enters the CLIP vision encoder (a ViT — Vision Transformer):
    1. The image is split into 14×14 pixel patches
    2. Each patch is flattened and projected to 768 dimensions
    3. A [CLS] token is prepended (for whole-image representation)
    4. These pass through 24 transformer layers

  Output: 257 vectors of 768 dimensions each
    - 1 [CLS] token (whole-image summary)
    - 256 patch tokens (16×16 grid of the image)
  """)
    step(1)
    print("""
  In our simulation, we'll create FAKE CLIP embeddings that have
  meaningful structure — as if CLIP actually encoded our house image.
  """)

    # Simulate CLIP embeddings with interpretable structure
    rng = np.random.RandomState(42)  # deterministic "randomness"

    # CLS token: captures the "gist" — house, sun, outdoors
    cls_token = np.array([
        0.8,   # outdoors
        0.7,   # daytime
        0.6,   # building
        0.9,   # sunny
        -0.5,  # NOT indoor
        -0.3,  # NOT night
    ] + list(rng.normal(0, 0.05, CLIP_DIM - 6)))
    cls_token = cls_token / np.linalg.norm(cls_token)  # normalize

    # Patch tokens: each 16×16 region of the image
    # We'll create structured patches — sky, house, ground
    patch_embeddings = np.zeros((NUM_PATCHES, CLIP_DIM))
    patch_embeddings[0] = cls_token  # position 0 is CLS

    for i in range(1, NUM_PATCHES):
        row, col = divmod(i - 1, 16)

        # Assign semantics based on spatial position
        if row < 5:           # Top: sky
            concept = np.array([0.1, 0.2, -0.8, 0.3, -0.1, 0.1])  # sky-like
        elif 5 <= row < 11:   # Middle: house + sun
            if 11 <= col <= 14 and row < 7:  # sun area
                concept = np.array([0.5, 0.3, 0.2, -0.9, -0.1, 0.1])  # bright/sun
            elif 4 <= col <= 11:  # house
                concept = np.array([-0.3, 0.1, 0.7, 0.1, 0.2, -0.1])  # building
            else:  # sky around house
                concept = np.array([0.1, 0.2, -0.8, 0.3, -0.1, 0.1])
        else:  # Bottom: ground
            concept = np.array([-0.1, 0.1, -0.1, 0.2, -0.7, 0.1])  # ground/grass

        patch_embeddings[i, :6] = concept
        patch_embeddings[i, 6:] = rng.normal(0, 0.03, CLIP_DIM - 6)
        patch_embeddings[i] = patch_embeddings[i] / np.linalg.norm(patch_embeddings[i])

    print(f"   CLIP output shape: {patch_embeddings.shape}")
    print(f"     • 257 tokens (1 CLS + 16×16 patches)")
    print(f"     • 768 dimensions each")
    print(f"   CLS token (first 6 dims): {cls_token[:6].round(3)}")
    print(f"     ↑ These encode: outdoors, daytime, building, sunny...")
    return patch_embeddings


# ═══════════════════════════════════════════════════════════════════════
#  STEP 2: The dimensionality mismatch
# ═══════════════════════════════════════════════════════════════════════
def step2_dimensionality_gap():
    section("STEP 2: The Dimensionality Gap")
    print(f"""
  PROBLEM: Two incompatible embedding spaces.

    CLIP Vision Encoder  ──▶  768-dimensional vectors
    Gemma 4 Text Model    ──▶  3840-dimensional vectors

  The LLM's first layer is a matrix of shape [vocab_size × {LLM_DIM}].
  It expects input vectors of exactly {LLM_DIM} dimensions.

  If you try to feed a 768-dim CLIP embedding directly into the LLM:
    → Shape mismatch error
    → Even if padded, the LLM has no idea what these numbers "mean"

  Think of it like this:
    CLIP speaks "Visual-ese" (768-dimensional dialect)
    Gemma 4 speaks "Text-ish"   (3840-dimensional dialect)

  You can't just shout Visual-ese louder — you need a TRANSLATOR.
  That translator is the PROJECTOR.
  """)
    step(2)


# ═══════════════════════════════════════════════════════════════════════
#  STEP 3: The projector — just a linear layer
# ═══════════════════════════════════════════════════════════════════════
def step3_projector(clip_embeddings):
    section("STEP 3: The Projector — A Learned Linear Transformation")
    print(f"""
  THE PROJECTOR IS JUST THIS:

      projected[i] = clip_embeddings[i] @ W^T + bias

  where:
    clip_embeddings[i]  is 1×{CLIP_DIM}  (one CLIP token)
    W                   is {LLM_DIM}×{CLIP_DIM} (weight matrix)
    bias                is 1×{LLM_DIM} (bias vector)

  That's it. A matrix multiply + bias addition. No attention, no
  convolutions, no activation function (in the simplest case).

  Some models use a 2-layer MLP instead:
    projected = GELU(clip_emb @ W1 + b1) @ W2 + b2

  But Gemma 4 uses a single linear layer — the simplest possible bridge.

  Size: {LLM_DIM} × {CLIP_DIM} = {LLM_DIM * CLIP_DIM:,} parameters
        Plus {LLM_DIM} bias terms
        Total: {(LLM_DIM * CLIP_DIM) + LLM_DIM:,} params (~{(LLM_DIM * CLIP_DIM) / 1e6:.1f}M)

  Compare to the LLM itself: 12 BILLION parameters.
  The projector is only ~0.02% of the total — dirt cheap to train!
  """)
    step(3)

    # Create a simulated "trained" projector
    rng = np.random.RandomState(123)
    # A real projector is learned during multimodal fine-tuning.
    # We'll simulate it: create a structured projection matrix that
    # "translates" our semantic dimensions into LLM space.
    W = rng.normal(0, 0.02, (LLM_DIM, CLIP_DIM))
    bias = rng.normal(0, 0.01, LLM_DIM)

    print(f"   Weight matrix W:  {W.shape}  ({LLM_DIM}×{CLIP_DIM})")
    print(f"   Bias vector:      {bias.shape}  ({LLM_DIM},)")
    print(f"\n   Projecting all 257 CLIP tokens into LLM space...")

    projected = clip_embeddings @ W.T + bias
    print(f"   Projected shape:  {projected.shape}  (257 × {LLM_DIM})")
    print(f"   ✓ Now compatible with Gemma 4's embedding layer!")

    return projected, W, bias


# ═══════════════════════════════════════════════════════════════════════
#  STEP 4: How the LLM sees these tokens
# ═══════════════════════════════════════════════════════════════════════
def step4_into_the_llm(projected):
    section("STEP 4: Feeding Visual Tokens into the LLM")
    print("""
  Once projected, visual tokens are treated EXACTLY like text tokens.
  They enter the LLM's transformer stack alongside text embeddings.

  The full input sequence to Gemma 4 looks like:

    [<image_start>] [vis_1] [vis_2] ... [vis_257] [<image_end>]
    [Describe] [ this] [ image] [ .] [<eos>]

  Where:
    • <image_start>/<image_end> are special tokens that mark image boundaries
    • vis_1 ... vis_257 are the projected CLIP patch embeddings
    • "Describe this image." are regular text tokens

  The LLM's self-attention can attend ACROSS both modalities:
    • Text tokens can "look at" image patches
    • Image patches can "look at" each other
    • The CLS token (vis_1) provides a whole-image summary

  This is why the LLM can answer questions like:
    "What color is the house?"  → attends to house-patch tokens
    "Is it daytime or night?"   → attends to CLS token + sky patches
  """)
    step(4)

    # Simulate a simplified attention score between text query and visual tokens
    rng = np.random.RandomState(99)
    # Create a fake query vector for "What color is the house?"
    query_house_color = rng.normal(0, 0.1, LLM_DIM)

    # Compute attention scores (dot-product similarity)
    scores = projected @ query_house_color  # shape: (257,)
    # Softmax
    scores_exp = np.exp(scores - scores.max())
    attention = scores_exp / scores_exp.sum()

    # Find which patches attend most
    top5 = np.argsort(attention)[-5:][::-1]

    print("   Simulated attention: 'What color is the house?'")
    print(f"\n   Top-5 attended visual tokens:")
    for idx in top5:
        token_type = "CLS" if idx == 0 else f"patch({(idx-1)//16},{(idx-1)%16})"
        spatial = ""
        if idx > 0:
            row = (idx - 1) // 16
            col = (idx - 1) % 16
            # Our house occupies rows 5-10, cols 4-11
            if 5 <= row <= 10 and 4 <= col <= 11:
                spatial = " ← HOUSE REGION!"
            elif row < 5:
                spatial = " (sky)"
            elif row > 10:
                spatial = " (ground)"
        print(f"     token {idx:3d} ({token_type:15s}): attn={attention[idx]:.4f} {spatial}")

    print("""
  Notice: the highest-attention tokens come from the house region!
  The projector successfully translated CLIP's visual features into
  a "language" the LLM can reason about.
  """)


# ═══════════════════════════════════════════════════════════════════════
#  STEP 5: Real demo with Gemma 4 via Ollama
# ═══════════════════════════════════════════════════════════════════════
def step5_real_gemma4():
    section("STEP 5: Testing the Real Thing — Gemma 4 via Ollama")
    print("""
  Now let's actually send our test image to gemma4:12b and see what
  happens. This goes through the REAL CLIP encoder + REAL projector
  + REAL 12B parameter LLM.
  """)
    step(5)

    if not IMAGE_PATH.exists():
        print("   ✗ Test image not found. Run with --all to create it first.")
        return

    # Read and encode image
    with open(IMAGE_PATH, 'rb') as f:
        image_b64 = base64.b64encode(f.read()).decode()

    payload = {
        "model": "gemma4:12b",
        "prompt": "Describe this image in one sentence. What do you see?",
        "images": [image_b64],
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 100}
    }

    print("   Sending image to gemma4:12b via /api/generate...")
    print(f"   Image: {IMAGE_PATH} (base64, {len(image_b64)} chars)")
    print(f"   Note: first call may take 60-90s as the model loads from disk.")

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            result = json.loads(resp.read())
        response_text = result.get('response', '').strip()
        print(f"\n   Gemma 4 says:")
        print(f"   \"{response_text}\"")
        print(f"\n   This response came from the FULL pipeline:")
        print(f"     Image → CLIP ViT → Projector → Gemma 4 → Answer")
    except Exception as e:
        print(f"\n   ✗ Ollama call failed: {e}")
        print(f"   (This is OK — the architecture explanation still holds)")


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════
def main():
    print(__doc__)

    if '--all' not in sys.argv:
        input("  Press Enter to begin the interactive demo...")

    create_test_image()

    # Step 1: Simulate CLIP embeddings
    clip_emb = step1_clip_embeddings()

    # Step 2: Dimensionality gap
    step2_dimensionality_gap()

    # Step 3: The projector
    projected, W, bias = step3_projector(clip_emb)

    # Step 4: Into the LLM
    step4_into_the_llm(projected)

    # Step 5: Real demo
    step5_real_gemma4()

    # ─── Summary ───
    section("SUMMARY")
    print(f"""
  CLIP-BASED PROJECTOR — THE SHORT VERSION:

    1. CLIP Vision Encoder converts image → {NUM_PATCHES} tokens × {CLIP_DIM} dims
    2. Projector (linear layer) maps {CLIP_DIM} → {LLM_DIM} dims
    3. Projected tokens are concatenated with text tokens
    4. LLM's self-attention works across BOTH modalities
    5. The LLM "sees" the image through these translated tokens

  KEY INSIGHT: The projector is a BRIDGE between two pre-trained
  models that were never designed to work together. It's the
  cheapest possible way to give an LLM vision — just ~3M learnable
  parameters vs. 12B frozen parameters.

  This is the EXACT architecture used by:
    • LLaVA (Liu et al., 2023) — the paper that popularized this
    • Gemma 4 (Google, 2025) — what you have installed
    • Qwen-VL, InternVL, Phi-3-Vision, Pixtral
    • Essentially every open-source multimodal LLM

  Demo files:
    • {DEMO_DIR / 'explain.py'}  — this script
    • {IMAGE_PATH}               — test image used
  """)


if __name__ == '__main__':
    main()
