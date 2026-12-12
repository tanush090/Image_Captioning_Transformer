
import torch
from PIL import Image
from transformers import ViTModel

from configs.config import (
    IMAGE_ENCODER_NAME,
    CHECKPOINT_DIR,
    DEVICE,
    MAX_LENGTH,
)

from src.preprocessing import (
    load_tokenizer,
    load_image_processor,
)

from src.model import ImageCaptioningDecoder


class ImageCaptionPredictor:

    def __init__(self):

        print("Initializing Image Caption Predictor...")

        self.device = DEVICE

        # Load tokenizer
        self.tokenizer = load_tokenizer()

        # Load image processor
        self.image_processor = load_image_processor()

        # Load pretrained ViT encoder
        self.image_encoder = ViTModel.from_pretrained(
            IMAGE_ENCODER_NAME
        ).to(self.device)

        self.image_encoder.eval()

        # Initialize Transformer decoder
        self.decoder = ImageCaptioningDecoder(
            vocab_size=len(self.tokenizer),
            pad_token_id=self.tokenizer.pad_token_id
        ).to(self.device)

        # Load trained checkpoint
        checkpoint_path = CHECKPOINT_DIR / "best_model.pth"

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device
        )

        self.decoder.load_state_dict(
            checkpoint["decoder_state_dict"]
        )

        self.decoder.eval()

        print("Model loaded successfully!")

    @torch.no_grad()
    def generate_caption(self, image):

        # Convert image to RGB
        image = image.convert("RGB")

        # Preprocess image
        processed_image = self.image_processor(
            images=image,
            return_tensors="pt"
        )

        pixel_values = processed_image["pixel_values"].to(
            self.device
        )

        # Extract image features using ViT
        image_features = self.image_encoder(
            pixel_values=pixel_values
        ).last_hidden_state

        # Start generation with BOS token
        generated_tokens = [
            self.tokenizer.bos_token_id
        ]

        # Greedy decoding
        for _ in range(MAX_LENGTH - 1):

            input_ids = torch.tensor(
                [generated_tokens],
                dtype=torch.long,
                device=self.device
            )

            # Predict next-token probabilities
            logits = self.decoder(
                input_ids,
                image_features
            )

            # Select the most probable next token
            next_token = logits[:, -1, :].argmax(
                dim=-1
            ).item()

            # Stop if EOS token is generated
            if next_token == self.tokenizer.eos_token_id:
                break

            generated_tokens.append(next_token)

        # Convert token IDs into readable caption
        caption = self.tokenizer.decode(
            generated_tokens[1:],
            skip_special_tokens=True
        )

        return caption
