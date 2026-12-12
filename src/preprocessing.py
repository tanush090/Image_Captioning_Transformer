
# ============================================================
# IMAGE AND CAPTION PREPROCESSING
# ============================================================

from transformers import AutoTokenizer, AutoImageProcessor

from configs.config import (
    TOKENIZER_NAME,
    IMAGE_ENCODER_NAME,
    MAX_LENGTH,
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN
)


# ============================================================
# 1. LOAD GPT-2 TOKENIZER
# ============================================================

def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME
    )

    # Add padding token
    tokenizer.add_special_tokens({
        "pad_token": PAD_TOKEN
    })

    # Add BOS and EOS tokens
    tokenizer.add_special_tokens({
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN
    })

    print("GPT-2 tokenizer loaded successfully!")
    print("Vocabulary size:", len(tokenizer))
    print("PAD token ID:", tokenizer.pad_token_id)
    print("BOS token ID:", tokenizer.bos_token_id)
    print("EOS token ID:", tokenizer.eos_token_id)

    return tokenizer


# ============================================================
# 2. LOAD VIT IMAGE PROCESSOR
# ============================================================

def load_image_processor():

    image_processor = AutoImageProcessor.from_pretrained(
        IMAGE_ENCODER_NAME
    )

    print("ViT image processor loaded successfully!")

    return image_processor


# ============================================================
# 3. CAPTION ENCODING
# ============================================================

def encode_caption(caption, tokenizer):

    token_ids = tokenizer(
        caption,
        add_special_tokens=False
    )["input_ids"]

    # Add beginning and ending tokens
    token_ids = (
        [tokenizer.bos_token_id]
        + token_ids
        + [tokenizer.eos_token_id]
    )

    # Truncate captions
    if len(token_ids) > MAX_LENGTH:

        token_ids = (
            token_ids[:MAX_LENGTH - 1]
            + [tokenizer.eos_token_id]
        )

    # Create attention mask
    attention_mask = [1] * len(token_ids)

    # Apply padding
    padding_length = MAX_LENGTH - len(token_ids)

    token_ids += (
        [tokenizer.pad_token_id] * padding_length
    )

    attention_mask += [0] * padding_length

    return token_ids, attention_mask


# ============================================================
# 4. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image, image_processor):

    image = image.convert("RGB")

    processed_image = image_processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = processed_image[
        "pixel_values"
    ].squeeze(0)

    return pixel_values
