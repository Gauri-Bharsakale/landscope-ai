"""
src/dataset_landcover.py

PyTorch Dataset for the land-cover classification task, trained on the
DeepGlobe Land Cover Classification dataset.

Verified dataset layout (confirmed against the actual Kaggle mirror):

    <deepglobe_root>/class_dict.csv    <- official class name -> RGB color map
    <deepglobe_root>/train/<id>_sat.jpg    <- RGB satellite tile
    <deepglobe_root>/train/<id>_mask.png   <- RGB-colored class mask

DeepGlobe ships 7 raw classes as distinct RGB colors. This project only
needs 5 (Forest, Water, Urban, Agriculture, Bare Land), so raw classes are
merged per MERGE_MAP below. "Unknown" pixels are mapped to IGNORE_INDEX
(255) and excluded from the loss in loss_functions.py — they are not
forced into any real class.
"""

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing import (
    load_rgb_image,
    resize_image,
    resize_mask,
    normalize_image,
    rgb_mask_to_class_index,
)

# Ignore index for the loss function — must match loss_functions.py's
# CrossEntropyLoss(ignore_index=...) setting.
IGNORE_INDEX: int = 255

# Merge DeepGlobe's 7 raw class names down to this project's 5 classes.
# "Unknown" intentionally maps to None -> IGNORE_INDEX at lookup time.
MERGE_MAP: Dict[str, Optional[str]] = {
    "urban_land": "Urban",
    "agriculture_land": "Agriculture",
    "rangeland": "Bare Land",
    "forest_land": "Forest",
    "water": "Water",
    "barren_land": "Bare Land",
    "unknown": None,
}

# Final class list -> integer index used by the model's output head.
# Must match configs/config.py's LandCoverConfig.CLASS_NAMES order exactly.
CLASS_TO_INDEX: Dict[str, int] = {
    "Forest": 0,
    "Water": 1,
    "Urban": 2,
    "Agriculture": 3,
    "Bare Land": 4,
}


class LandCoverDataset(Dataset):
    """Loads DeepGlobe satellite tiles and merged 5-class label masks.

    Args:
        deepglobe_root: Path to the DeepGlobe dataset root (contains
            class_dict.csv and train/ subfolder).
        img_size: Target square size to resize every image/mask to.
        split: Which subfolder to load from ("train" or "valid").
        transform: Optional callable applied to (image, mask) numpy
            arrays for data augmentation.
    """

    def __init__(
        self,
        deepglobe_root: str,
        img_size: int = 256,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        self.root = Path(deepglobe_root)
        self.split_dir = self.root / split
        self.img_size = img_size
        self.transform = transform

        self.color_to_index = self._build_color_to_index_map(
            self.root / "class_dict.csv"
        )
        self.sample_ids = self._discover_samples()

    @staticmethod
    def _build_color_to_index_map(class_dict_path: Path) -> Dict[Tuple[int, int, int], int]:
        """Read class_dict.csv and build a direct RGB-color -> merged-class-
        index lookup, applying MERGE_MAP and CLASS_TO_INDEX in one pass."""
        color_to_index: Dict[Tuple[int, int, int], int] = {}

        with open(class_dict_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # class_dict.csv columns are: name, r, g, b
                raw_name = row["name"].strip().lower().replace(" ", "_")
                color = (int(row["r"]), int(row["g"]), int(row["b"]))

                merged_name = MERGE_MAP.get(raw_name)
                if merged_name is None:
                    continue  # "unknown" (and any unmapped class) -> left
                                # as background 0 in rgb_mask_to_class_index,
                                # then overwritten to IGNORE_INDEX below.
                color_to_index[color] = CLASS_TO_INDEX[merged_name]

        return color_to_index

    def _discover_samples(self) -> List[str]:
        """Find every '<id>_sat.jpg' that has a matching '<id>_mask.png'."""
        sat_files = sorted(self.split_dir.glob("*_sat.jpg"))
        ids = []
        for sat_path in sat_files:
            sample_id = sat_path.name.replace("_sat.jpg", "")
            mask_path = self.split_dir / f"{sample_id}_mask.png"
            if mask_path.exists():
                ids.append(sample_id)
        if not ids:
            raise RuntimeError(f"No sat/mask pairs found in {self.split_dir}")
        return ids

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample_id = self.sample_ids[idx]

        # --- Load ---
        image = load_rgb_image(self.split_dir / f"{sample_id}_sat.jpg")
        mask_rgb = load_rgb_image(self.split_dir / f"{sample_id}_mask.png")

        # --- Convert colored mask -> class-index mask ---
        # Pixels whose color isn't in color_to_index (i.e. "unknown")
        # default to 0 from rgb_mask_to_class_index, so we explicitly
        # mark them as IGNORE_INDEX afterward using a color-match check.
        mask_indices = rgb_mask_to_class_index(mask_rgb, self.color_to_index)
        known_colors = np.array(list(self.color_to_index.keys()), dtype=np.uint8)
        is_known = np.any(
            np.all(mask_rgb[:, :, None, :] == known_colors[None, None, :, :], axis=-1),
            axis=-1,
        )
        mask_indices = np.where(is_known, mask_indices, IGNORE_INDEX).astype(np.uint8)

        # --- Preprocess (shared functions) ---
        image = resize_image(image, self.img_size)
        mask_indices = resize_mask(mask_indices, self.img_size)

        # --- Augmentation hook ---
        if self.transform is not None:
            image, mask_indices = self.transform(image, mask_indices)

        # --- Normalize + convert to CHW torch tensor ---
        image = normalize_image(image)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask_indices).long()

        return image_tensor, mask_tensor