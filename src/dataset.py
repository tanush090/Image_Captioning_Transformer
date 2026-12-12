
# ============================================================
# PYTORCH DATASET CLASSES
# ============================================================

import torch
from torch.utils.data import Dataset

from src.preprocessing import (
    encode_caption,
    preprocess_image
)


# ============================================================
# 1. TRAINING DATASET
# ============================================================

class ImageCaptionDataset(Dataset):
    """
    PyTorch Dataset for image-caption pairs.

    Each image contributes five separate caption samples.
    """

    def __init__(
        self,
        hf_dataset,
        image_processor,
        tokenizer
    ):

        self.hf_dataset = hf_dataset
        self.image_processor = image_processor
        self.tokenizer = tokenizer

        self.captions_per_image = 5

    def __len__(self):

        return (
            len(self.hf_dataset)
            * self.captions_per_image
        )

    def __getitem__(self, index):

        # Find image and caption indices
        image_index = index // self.captions_per_image
        caption_index = index % self.captions_per_image

        # Retrieve dataset record
        record = self.hf_dataset[image_index]

        image = record["image"].convert("RGB")

        caption = record["original_alt_text"][caption_index]

        # Preprocess image for ViT
        pixel_values = preprocess_image(
            image,
            self.image_processor
        )

        # Encode caption using GPT-2 tokenizer
        token_ids, attention_mask = encode_caption(
            caption,
            self.tokenizer
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": torch.tensor(
                token_ids,
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_mask,
                dtype=torch.long
            )
        }


# ============================================================
# 2. EVALUATION DATASET
# ============================================================

class ImageEvaluationDataset(Dataset):
    """
    Evaluation dataset: one sample per image.

    All five reference captions remain available
    in the original Hugging Face dataset.

    The first caption is used for validation loss.
    """

    def __init__(
        self,
        hf_dataset,
        image_processor,
        tokenizer
    ):

        self.hf_dataset = hf_dataset
        self.image_processor = image_processor
        self.tokenizer = tokenizer

    def __len__(self):

        return len(self.hf_dataset)

    def __getitem__(self, index):

        record = self.hf_dataset[index]

        # Process image
        image = record["image"].convert("RGB")

        pixel_values = preprocess_image(
            image,
            self.image_processor
        )

        # Use first caption for evaluation loss
        caption = record["original_alt_text"][0]

        token_ids, attention_mask = encode_caption(
            caption,
            self.tokenizer
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": torch.tensor(
                token_ids,
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_mask,
                dtype=torch.long
            )
        }
