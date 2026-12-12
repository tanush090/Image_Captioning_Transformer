
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import ViTModel

from configs.config import (
    DATASET_NAME,
    IMAGE_ENCODER_NAME,
    BATCH_SIZE,
    NUM_WORKERS,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    USE_AMP,
    GRADIENT_CLIP,
    SCHEDULER_FACTOR,
    SCHEDULER_PATIENCE,
    MIN_LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    CHECKPOINT_DIR,
    DEVICE,
)

from src.preprocessing import load_tokenizer, load_image_processor
from src.dataset import ImageCaptionDataset, ImageEvaluationDataset
from src.model import ImageCaptioningDecoder


# ============================================================
# 1. LOAD DATASET AND PREPROCESSING COMPONENTS
# ============================================================

def prepare_data():

    print("Loading Flickr30k dataset...")

    dataset = load_dataset(DATASET_NAME)

    tokenizer = load_tokenizer()
    image_processor = load_image_processor()

    train_dataset = ImageCaptionDataset(
        dataset["train"],
        image_processor,
        tokenizer
    )

    val_dataset = ImageEvaluationDataset(
        dataset["validation"],
        image_processor,
        tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    return train_loader, val_loader, tokenizer, image_processor


# ============================================================
# 2. LOAD FROZEN VIT ENCODER
# ============================================================

def load_image_encoder():

    print("Loading pretrained ViT encoder...")

    image_encoder = ViTModel.from_pretrained(
        IMAGE_ENCODER_NAME
    )

    image_encoder.to(DEVICE)

    # Freeze all ViT parameters
    for parameter in image_encoder.parameters():
        parameter.requires_grad = False

    image_encoder.eval()

    print("ViT encoder loaded and frozen.")

    return image_encoder


# ============================================================
# 3. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    image_encoder,
    decoder,
    train_loader,
    optimizer,
    criterion,
    scaler,
    use_amp
):

    decoder.train()
    image_encoder.eval()

    total_loss = 0.0
    total_tokens = 0

    for batch in train_loader:

        pixel_values = batch["pixel_values"].to(
            DEVICE,
            non_blocking=True
        )

        input_ids = batch["input_ids"].to(
            DEVICE,
            non_blocking=True
        )

        # Teacher forcing
        input_tokens = input_ids[:, :-1]
        target_tokens = input_ids[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        # Extract image features without updating ViT
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                image_features = image_encoder(
                    pixel_values=pixel_values
                ).last_hidden_state

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            logits = decoder(
                input_tokens,
                image_features
            )

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                target_tokens.reshape(-1)
            )

        # Backpropagation with gradient scaling
        scaler.scale(loss).backward()

        # Unscale gradients before clipping
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            decoder.parameters(),
            max_norm=GRADIENT_CLIP
        )

        scaler.step(optimizer)
        scaler.update()

        valid_tokens = target_tokens.ne(
            decoder.pad_token_id
        ).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)


# ============================================================
# 4. VALIDATION
# ============================================================

def validate_one_epoch(
    image_encoder,
    decoder,
    val_loader,
    criterion,
    use_amp
):

    image_encoder.eval()
    decoder.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for batch in val_loader:

            pixel_values = batch["pixel_values"].to(
                DEVICE,
                non_blocking=True
            )

            input_ids = batch["input_ids"].to(
                DEVICE,
                non_blocking=True
            )

            input_tokens = input_ids[:, :-1]
            target_tokens = input_ids[:, 1:]

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):

                image_features = image_encoder(
                    pixel_values=pixel_values
                ).last_hidden_state

                logits = decoder(
                    input_tokens,
                    image_features
                )

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    target_tokens.reshape(-1)
                )

            valid_tokens = target_tokens.ne(
                decoder.pad_token_id
            ).sum().item()

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)


# ============================================================
# 5. COMPLETE TRAINING PIPELINE
# ============================================================

def train_model():

    train_loader, val_loader, tokenizer, _ = prepare_data()

    image_encoder = load_image_encoder()

    decoder = ImageCaptioningDecoder(
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id
    ).to(DEVICE)

    print(
        "Trainable decoder parameters:",
        sum(
            parameter.numel()
            for parameter in decoder.parameters()
            if parameter.requires_grad
        )
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_token_id
    )

    optimizer = torch.optim.AdamW(
        decoder.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LEARNING_RATE
    )

    use_amp = USE_AMP and DEVICE.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    best_val_loss = float("inf")
    patience_counter = 0

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(EPOCHS):

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        train_loss = train_one_epoch(
            image_encoder,
            decoder,
            train_loader,
            optimizer,
            criterion,
            scaler,
            use_amp
        )

        val_loss = validate_one_epoch(
            image_encoder,
            decoder,
            val_loader,
            criterion,
            use_amp
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training Loss:   {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Learning Rate:   {current_lr:.8f}")

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            checkpoint_path = CHECKPOINT_DIR / "best_model.pth"

            torch.save(
                {
                    "epoch": epoch + 1,
                    "decoder_state_dict": decoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "config": {
                        "vocab_size": len(tokenizer),
                        "pad_token_id": tokenizer.pad_token_id
                    }
                },
                checkpoint_path
            )

            print("Best model checkpoint saved.")

        else:

            patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("Early stopping triggered.")
            break

    print("\nTraining completed.")
    print(f"Best Validation Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    train_model()
