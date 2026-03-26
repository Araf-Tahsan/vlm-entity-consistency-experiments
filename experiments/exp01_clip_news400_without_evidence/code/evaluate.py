"""
run_clip.py
-----------
Loads CLIP (ViT-L/14), reads questions from a .jsonl file,
and for each question+image produces a yes/no answer by comparing
similarity scores. Saves results to output/model_answers/clip.jsonl

HOW CLIP ANSWERS YES/NO:
  For each question about entity X, we create two candidate texts:
    YES candidate: "a photo consistent with X"
    NO  candidate: "a photo not consistent with X"
  CLIP scores both against the image. Whichever scores higher = the answer.

TO SWITCH TO A DIFFERENT MODEL:
  You would replace this file with a new inference script.
  The output format (jsonl with 'response' and 'probText' fields) must stay the same
  so that evaluate.py works without any changes.
  Models you could swap in: LLaVA-1.5-7B, InstructBLIP, Qwen-VL, etc.
"""

import json
import os
import torch
import clip
from PIL import Image
from tqdm import tqdm


# ─────────────────────────────────────────────
# CONFIGURATION — change these paths if needed
# ─────────────────────────────────────────────
QUESTIONS_FILE = r"D:\CSE499A\news_eval\questions\questions.jsonl"
IMAGES_FOLDER  = r"D:\CSE499A\news_eval\images"
OUTPUT_FILE    = r"D:\CSE499A\news_eval\output\model_answers\clip.jsonl"
MODEL_NAME     = "ViT-L/14"   # CLIP model variant — do not change unless you know what you're doing
# ─────────────────────────────────────────────


def extract_entity_name(question_text: str) -> str:
    """
    Pulls the entity name out of questions like:
      'Is any person from the image consistent with boris becker?'
    Returns: 'boris becker'

    Works by finding the phrase 'consistent with' and taking everything after it,
    stripping the trailing question mark.
    """
    marker = "consistent with"
    idx = question_text.lower().find(marker)
    if idx == -1:
        # fallback: just use the whole question as entity name
        return question_text.strip().rstrip("?")
    entity = question_text[idx + len(marker):].strip().rstrip("?").strip()
    return entity


def build_candidates(entity_name: str):
    """
    Creates the two text candidates CLIP will score against the image.
    Returns: (yes_text, no_text)
    """
    yes_text = f"a photo consistent with {entity_name}"
    no_text  = f"a photo not consistent with {entity_name}"
    return yes_text, no_text


def load_image_safe(image_path: str):
    """
    Loads an image from disk. Returns None if the file does not exist
    instead of crashing, so we can skip missing images gracefully.
    """
    if not os.path.exists(image_path):
        return None
    try:
        img = Image.open(image_path).convert("RGB")
        return img
    except Exception as e:
        print(f"  [WARNING] Could not open image {image_path}: {e}")
        return None


def run_clip_inference():
    # ── 1. Set up device ──────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("  WARNING: GPU not detected. Running on CPU will be very slow.")

    # ── 2. Load CLIP model ────────────────────────────────────────────────────
    print(f"Loading CLIP model: {MODEL_NAME} ...")
    model, preprocess = clip.load(MODEL_NAME, device=device)
    model.eval()  # inference mode — disables dropout etc.
    print("Model loaded successfully.\n")

    # ── 3. Make sure output folder exists ─────────────────────────────────────
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    # ── 4. Read questions ─────────────────────────────────────────────────────
    questions = []
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))

    print(f"Loaded {len(questions)} questions from {QUESTIONS_FILE}")
    print("Starting inference...\n")

    skipped = 0
    answered = 0

    # ── 5. Open output file and process each question ─────────────────────────
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for item in tqdm(questions, desc="Processing", unit="question"):

            question_id = item["question_id"]
            question    = item["question"]
            entity_type = item["entity"]
            testlabel   = item["testlabel"]
            set_name    = item["set"]
            entity_id   = item["entityID"]
            g_truth     = item["gTruth"]
            g_wrong     = item["gWrong"]

            # Build image path — the .jsonl uses relative paths like ./_datasets/...
            # We use just the filename and look in our images folder instead
            image_filename = os.path.basename(item["image"])
            image_path = os.path.join(IMAGES_FOLDER, image_filename)

            # Load image
            image = load_image_safe(image_path)
            if image is None:
                print(f"\n  [SKIP] Image not found: {image_path}")
                skipped += 1
                continue

            # Extract entity name from question text
            entity_name = extract_entity_name(question)

            # Build yes/no text candidates
            yes_text, no_text = build_candidates(entity_name)

            # ── CLIP Inference ─────────────────────────────────────────────
            # Preprocess image and tokenize both text candidates
            image_tensor = preprocess(image).unsqueeze(0).to(device)  # shape: [1, 3, 224, 224]
            text_tokens  = clip.tokenize([yes_text, no_text]).to(device)  # shape: [2, 77]

            with torch.no_grad():
                image_features = model.encode_image(image_tensor)
                text_features  = model.encode_text(text_tokens)

                # Normalize both feature vectors (standard for CLIP)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features  = text_features  / text_features.norm(dim=-1, keepdim=True)

                # Cosine similarity between image and each text candidate
                # Higher score = better match
                similarities = (image_features @ text_features.T).squeeze(0)  # shape: [2]
                yes_score = similarities[0].item()
                no_score  = similarities[1].item()

            # The candidate with the higher score is the model's answer
            response = "yes" if yes_score >= no_score else "no"

            # probText mirrors response — CLIP doesn't have a separate "probability text"
            # so we set it equal to response so the evaluate.py logic works correctly
            prob_text = response

            # ── Write result ───────────────────────────────────────────────
            result = {
                "question_id": question_id,
                "image":       item["image"],
                "question":    question,
                "entity":      entity_type,
                "testlabel":   testlabel,
                "set":         set_name,
                "entityID":    entity_id,
                "gTruth":      g_truth,
                "gWrong":      g_wrong,
                "response":    response,
                "probText":    prob_text,
                "yes_score":   round(yes_score, 6),
                "no_score":    round(no_score, 6),
            }
            out_f.write(json.dumps(result) + "\n")
            answered += 1

    # ── 6. Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"Done.")
    print(f"  Questions answered : {answered}")
    print(f"  Questions skipped  : {skipped} (image not found)")
    print(f"  Results saved to   : {OUTPUT_FILE}")
    print(f"{'='*50}")


if __name__ == "__main__":
    run_clip_inference()