
from pathlib import Path
import torch

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"

# Create required directories
for directory in [DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASET_NAME = "AnyModal/flickr30k"

BATCH_SIZE = 32
NUM_WORKERS = 2


# ============================================================
# IMAGE ENCODER CONFIGURATION
# ============================================================

IMAGE_ENCODER_NAME = "google/vit-base-patch16-224-in21k"

IMAGE_SIZE = 224


# ============================================================
# TOKENIZER CONFIGURATION
# ============================================================

TOKENIZER_NAME = "gpt2"

MAX_LENGTH = 40

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|startoftext|>"
EOS_TOKEN = "<|endoftext|>"

# Token IDs and vocabulary size are obtained
# dynamically after loading and configuring the tokenizer.


# ============================================================
# TRANSFORMER DECODER CONFIGURATION
# ============================================================

D_MODEL = 512
NUM_HEADS = 8
NUM_DECODER_LAYERS = 4
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

EPOCHS = 15

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

USE_AMP = True
GRADIENT_CLIP = 1.0


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
MIN_LEARNING_RATE = 1e-7


# ============================================================
# EARLY STOPPING
# ============================================================

EARLY_STOPPING_PATIENCE = 3


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
