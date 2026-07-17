"""
src/dataset_oscd.py

PyTorch Dataset for the OSCD change-detection task.

Verified dataset layout (confirmed against the actual Kaggle mirror, not
assumed from documentation):

    <oscd_root>/images/Onera Satellite Change Detection dataset - Images/
        <city>/pair/img1.png   <- Time 1 RGB, pre-aligned
        <city>/pair/img2.png   <- Time 2 RGB, pre-aligned

    <oscd_root>/train_labels/Onera Satellite Change Detection dataset - Train Labels/
        <city>/cm/<city>-cm.tif   <- ground truth, values {1, 2}

Only cities present under train_labels/ have ground truth — OSCD's public
test-city labels are withheld from this distribution. This class therefore
auto-discovers the usable city list from train_labels/ and performs its
OWN deterministic train/val split across those cities (rather than trying
to use OSCD's original train/test split, which would leave zero labeled
validation data).
"""

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing import (
    load_rgb_image,
    load_label_tif,
    resize_image,
    resize_mask,
    normalize_image,
    remap_oscd_label,
)


class OSCDDataset(Dataset):
    """Loads T1/T2 RGB image pairs and binary change masks from OSCD.

    Args:
        oscd_root: Path to the OSCD dataset root (contains images/ and
            train_labels/ subfolders).
        img_size: Target square size to resize every image/mask to.
        split: One of "train" or "val".
        val_ratio: Fraction of usable cities held out for validation.
        seed: Random seed for the deterministic city split.
        transform: Optional callable applied to (t1, t2, mask) numpy
            arrays for data augmentation. Left as a hook for
            augmentation.py — this class has no augmentation logic itself.
    """

    IMAGES_SUBDIR = "images/Onera Satellite Change Detection dataset - Images"
    LABELS_SUBDIR = "train_labels/Onera Satellite Change Detection dataset - Train Labels"

    def __init__(
        self,
        oscd_root: str,
        img_size: int = 256,
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        transform: Optional[Callable] = None,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got: {split}")

        self.oscd_root = Path(oscd_root)
        self.images_root = self.oscd_root / self.IMAGES_SUBDIR
        self.labels_root = self.oscd_root / self.LABELS_SUBDIR
        self.img_size = img_size
        self.transform = transform

        all_cities = self._discover_labeled_cities()
        self.cities = self._split_cities(all_cities, split, val_ratio, seed)

    def _discover_labeled_cities(self) -> List[str]:
        """Return city names that have both a pair/ folder and a cm/ label."""
        cities = []
        for entry in sorted(self.labels_root.iterdir()):
            if not entry.is_dir():
                continue  # skips README.txt etc.
            city_name = entry.name
            has_images = (self.images_root / city_name / "pair").exists()
            has_label = (entry / "cm").exists()
            if has_images and has_label:
                cities.append(city_name)
        if not cities:
            raise RuntimeError(
                f"No usable cities found under {self.labels_root}. "
                "Check that the dataset was extracted correctly."
            )
        return cities

    @staticmethod
    def _split_cities(
        cities: List[str], split: str, val_ratio: float, seed: int
    ) -> List[str]:
        """Deterministic shuffle + split, so train/val are reproducible
        across notebook re-runs (critical for fair evaluation)."""
        rng = np.random.default_rng(seed)
        shuffled = cities.copy()
        rng.shuffle(shuffled)

        num_val = max(1, int(len(shuffled) * val_ratio))
        val_cities = shuffled[:num_val]
        train_cities = shuffled[num_val:]

        return train_cities if split == "train" else val_cities

    def _find_label_tif(self, city: str) -> Path:
        """The label filename is '<city>-cm.tif' — verified from actual
        listing (e.g. 'abudhabi-cm.tif'), not a fixed generic name."""
        cm_dir = self.labels_root / city / "cm"
        candidates = list(cm_dir.glob("*-cm.tif"))
        if not candidates:
            raise FileNotFoundError(f"No *-cm.tif found in {cm_dir}")
        return candidates[0]

    def __len__(self) -> int:
        return len(self.cities)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        city = self.cities[idx]
        pair_dir = self.images_root / city / "pair"

        # --- Load ---
        t1 = load_rgb_image(pair_dir / "img1.png")
        t2 = load_rgb_image(pair_dir / "img2.png")
        label_raw = load_label_tif(self._find_label_tif(city))

        # --- Preprocess (shared, framework-agnostic functions) ---
        t1 = resize_image(t1, self.img_size)
        t2 = resize_image(t2, self.img_size)
        label = resize_mask(label_raw, self.img_size)
        label = remap_oscd_label(label)

        # --- Augmentation hook (no-op unless a transform is supplied) ---
        if self.transform is not None:
            t1, t2, label = self.transform(t1, t2, label)

        # --- Normalize + convert to CHW torch tensors ---
        t1 = normalize_image(t1)
        t2 = normalize_image(t2)

        t1_tensor = torch.from_numpy(t1).permute(2, 0, 1).float()
        t2_tensor = torch.from_numpy(t2).permute(2, 0, 1).float()
        label_tensor = torch.from_numpy(label).long()

        return t1_tensor, t2_tensor, label_tensor