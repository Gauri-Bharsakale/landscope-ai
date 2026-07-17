"""
configs/config.py

Single source of truth for all paths, hyperparameters, and constants
used across the landscope-ai project.

Design note
-----------
This project trains TWO independent models that share one input contract:

1. LandCoverConfig  -> multi-class semantic segmentation (5 land-cover classes)
                       trained on the DeepGlobe Land Cover dataset.
2. ChangeDetectionConfig -> binary semantic segmentation (change / no-change)
                       trained on the OSCD dataset.

Both models are trained on RGB-only, 256x256 patches so that at inference
time the Streamlit app can feed the SAME satellite image pair into both
models without any band/resolution mismatch.

Every other module (dataset, model, train, inference, app) imports from
this file instead of hardcoding values. Change a hyperparameter here once,
and it propagates everywhere.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


# --------------------------------------------------------------------------- #
# Shared project-wide settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    """Settings shared by every module: the common input contract, seeds,
    and top-level directory layout. This is the class most files import."""

    # --- Reproducibility ---
    SEED: int = 42

    # --- Common input contract (see module docstring) ---
    IMG_SIZE: int = 256          # both models trained/inferred at 256x256
    IN_CHANNELS: int = 3         # RGB only (no multispectral bands)

    # --- Project directory layout (relative to project root) ---
    ROOT_DIR: Path = Path(__file__).resolve().parent.parent
    MODELS_DIR: Path = ROOT_DIR / "models"
    OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
    DEMO_SAMPLES_DIR: Path = ROOT_DIR / "demo_samples"

    # --- Saved model filenames (copied in from Colab after training) ---
    LANDCOVER_MODEL_PATH: Path = MODELS_DIR / "landcover_unet.pth"
    CHANGE_MODEL_PATH: Path = MODELS_DIR / "change_detection_unet.pth"

    # --- Device (used by inference/train scripts) ---
    DEVICE: str = "cuda"  # train.py falls back to "cpu" automatically if unavailable


# --------------------------------------------------------------------------- #
# Land Cover Classification model config (trained on DeepGlobe)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LandCoverConfig:
    """Config for the 5-class land-cover semantic segmentation model.

    DeepGlobe ships 7 raw classes; we merge them down to the 5 requested
    classes via CLASS_MERGE_MAP (defined in preprocessing.py, referenced
    here only as the resulting class list)."""

    NUM_CLASSES: int = 5
    CLASS_NAMES: Tuple[str, ...] = (
        "Forest",
        "Water",
        "Urban",
        "Agriculture",
        "Bare Land",
    )

    # RGB colors for visualizing each class in classified output maps
    CLASS_COLORS: Dict[str, Tuple[int, int, int]] = field(
        default_factory=lambda: {
            "Forest": (34, 139, 34),        # forest green
            "Water": (30, 144, 255),        # dodger blue
            "Urban": (200, 30, 30),         # brick red
            "Agriculture": (240, 200, 60),  # wheat yellow
            "Bare Land": (150, 120, 90),    # earthy brown
        }
    )

    # --- Training hyperparameters (Colab only) ---
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 40
    VAL_SPLIT: float = 0.15
    TEST_SPLIT: float = 0.10


# --------------------------------------------------------------------------- #
# Change Detection model config (trained on OSCD)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChangeDetectionConfig:
    """Config for the binary change-detection model. Input is a T1/T2
    RGB pair, concatenated channel-wise (6 input channels) into a
    Siamese-style early-fusion U-Net."""

    NUM_CLASSES: int = 1          # binary -> single sigmoid output channel
    INPUT_CHANNELS: int = 6       # T1 (3) + T2 (3) concatenated
    CHANGE_THRESHOLD: float = 0.5  # probability threshold for binary map

    # --- Training hyperparameters (Colab only) ---
    BATCH_SIZE: int = 8
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 60
    VAL_SPLIT: float = 0.20


# Convenient singleton instances — import these directly:
#   from configs.config import cfg, lc_cfg, cd_cfg
cfg = Config()
lc_cfg = LandCoverConfig()
cd_cfg = ChangeDetectionConfig()