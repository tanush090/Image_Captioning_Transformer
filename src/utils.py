#This file contains helper functions for saving generated captions and training results.

import json
from pathlib import Path
from PIL import Image

from configs.config import OUTPUT_DIR


# ============================================================
# 1. CREATE OUTPUT DIRECTORIES
# ============================================================

SAMPLE_DIR = OUTPUT_DIR / "sample_predictions"

SAMPLE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. SAVE IMAGE WITH GENERATED CAPTION
# ============================================================

def save_prediction(image, caption, image_name="prediction"):

    image = image.convert("RGB")

    safe_name = Path(image_name).stem

    image_path = SAMPLE_DIR / f"{safe_name}.jpg"
    caption_path = SAMPLE_DIR / f"{safe_name}.txt"

    # Save input image
    image.save(image_path)

    # Save generated caption
    with open(caption_path, "w", encoding="utf-8") as file:
        file.write(caption)

    print("Prediction saved:")
    print("Image:", image_path)
    print("Caption:", caption_path)


# ============================================================
# 3. SAVE TRAINING HISTORY
# ============================================================

def save_training_history(training_history):

    history_path = OUTPUT_DIR / "training_history.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(
            training_history,
            file,
            indent=4
        )

    print("Training history saved:", history_path)
