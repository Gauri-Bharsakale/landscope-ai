"""
src/preprocessing.py

Pure, stateless preprocessing functions shared across the whole project.

Design rule: every function here takes numpy arrays in and returns numpy
arrays out — NO PyTorch tensors, NO file-path assumptions beyond a single
image at a time. This is deliberate: these exact functions are reused
unchanged in Colab (dataset loading) and in VS Code (Streamlit inference),
so a user-uploaded image is guaranteed to be processed identically to how
training data was processed.
"""

from pathlib import Path
from typing import Union

import cv2
import numpy as np
import rasterio


def load_rgb_image(path: Union[str, Path]) -> np.ndarray:
    """Load a standard RGB image (png/jpg) from disk.

    Args:
        path: Path to an RGB image file (e.g. OSCD's pair/img1.png or
              a DeepGlobe *_sat.jpg tile).

    Returns:
        np.ndarray of shape (H, W, 3), dtype uint8, channel order RGB.

    Raises:
        FileNotFoundError: if OpenCV fails to read the file (bad path).
    """
    # cv2.imread returns BGR by default — we convert to RGB immediately
    # so every downstream function can assume RGB without re-checking.
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_label_tif(path: Union[str, Path], band: int = 1) -> np.ndarray:
    """Load a single-band label/mask GeoTIFF (e.g. OSCD's cm.tif).

    Args:
        path: Path to the .tif file.
        band: 1-indexed band number to read (rasterio convention).

    Returns:
        np.ndarray of shape (H, W), same dtype as the source file.
    """
    with rasterio.open(str(path)) as src:
        return src.read(band)


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize an RGB image to (size, size) using bilinear interpolation.

    Bilinear is used for RGB images because it produces smooth, visually
    correct results — appropriate for continuous pixel intensities.
    """
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize a categorical label mask to (size, size) using nearest-neighbor.

    Nearest-neighbor (NOT bilinear) is mandatory for masks: interpolating
    between class indices (e.g. averaging class 1 and class 3) would
    invent a nonsensical class 2 at the boundary. This preserves exact
    label values.
    """
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale a uint8 RGB image from [0, 255] to a float32 [0.0, 1.0] range.

    Simple min-max scaling (rather than ImageNet mean/std normalization)
    is used here because we are training U-Net from scratch, not
    fine-tuning an ImageNet-pretrained backbone.
    """
    return (image.astype(np.float32)) / 255.0


def rgb_mask_to_class_index(mask_rgb: np.ndarray, color_to_index: dict) -> np.ndarray:
    """Convert an RGB-colored segmentation mask into a single-channel
    class-index mask using an exact color -> index lookup.

    Used for datasets like DeepGlobe where each class is represented as
    a distinct RGB color rather than an integer label.

    Args:
        mask_rgb: np.ndarray of shape (H, W, 3), dtype uint8.
        color_to_index: dict mapping (R, G, B) tuples to integer class
            indices. Colors not present in this dict are left as 0
            unless explicitly mapped — callers should ensure every
            color in the dataset is covered.

    Returns:
        np.ndarray of shape (H, W), dtype uint8, containing class indices.
    """
    height, width, _ = mask_rgb.shape
    index_mask = np.zeros((height, width), dtype=np.uint8)
    for color, class_idx in color_to_index.items():
        matches = np.all(mask_rgb == np.array(color, dtype=np.uint8), axis=-1)
        index_mask[matches] = class_idx
    return index_mask


def remap_oscd_label(label: np.ndarray) -> np.ndarray:
    """Remap OSCD's raw cm.tif convention {1=no-change, 2=change} to the
    standard binary-segmentation convention {0=no-change, 1=change}.

    This mapping was verified directly against the dataset (cm.tif unique
    values confirmed as [1, 2]) rather than assumed from documentation.
    """
    remapped = np.zeros_like(label, dtype=np.uint8)
    remapped[label == 2] = 1
    return remapped