"""
Custom PyTorch Dataset & DataLoaders for Deepfake Detection
============================================================

Provides a Dataset class that loads labelled images from the directory
structure, optionally computes ELA features, and returns tensors ready
for training or inference.

Two layouts are supported.  The layout is detected from the folder names.

Binary (legacy, 1-output model)::

    <root_dir>/{train,valid,test}/
        real/   (label 0)
        fake/   (label 1)

Four categories (FR-4, 4-output model)::

    <root_dir>/{train,valid,test}/
        real/          (label 0, "Likely Real")
        ai_generated/  (label 1, "Likely AI-Generated")
        edited/        (label 2, "Likely Edited")
        unclear/       (label 3, "Result Unclear", optional: ambiguous images)

The dataset root defaults to ``<repo>/Dataset`` or the ``DATASET_DIR``
environment variable.
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.features import compute_ela
from src.paths import DEFAULT_DATA_DIR
from src.transforms import (
    get_train_transforms,
    get_valid_transforms,
    get_ela_transforms,
)

# Allowed image file extensions (FR-1 / FR-9: JPEG, PNG, WebP)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

BINARY_CLASS_DIRS = ("real", "fake")
CATEGORY_CLASS_DIRS = ("real", "ai_generated", "edited", "unclear")


def detect_class_dirs(root_dir, split="train"):
    """
    Return the class folder names for the dataset layout in use.

    The four-category layout is used when ``ai_generated`` or ``edited``
    folders exist; otherwise the binary real/fake layout.
    """
    split_dir = os.path.join(root_dir, split)
    if any(os.path.isdir(os.path.join(split_dir, d)) for d in ("ai_generated", "edited")):
        return CATEGORY_CLASS_DIRS
    return BINARY_CLASS_DIRS


def num_outputs_for(class_dirs):
    """Model head size for a layout: 1 for binary, 4 for the categories."""
    return 1 if tuple(class_dirs) == BINARY_CLASS_DIRS else len(CATEGORY_CLASS_DIRS)


# =============================================================================
# Dataset
# =============================================================================

class DeepfakeDataset(Dataset):
    """
    PyTorch Dataset for deepfake detection.

    Each sample is returned as a tuple ``(tensor, label)`` where *tensor*
    is either a 3-channel RGB tensor or a 6-channel RGB+ELA tensor,
    depending on ``use_ela``, and *label* is the index of its class folder.

    Args:
        root_dir (str): Path to the dataset root.
        split (str): One of ``"train"``, ``"valid"``, or ``"test"``.
        transform: Albumentations pipeline for the RGB image.
        ela_transform: Albumentations pipeline for the ELA image.
        use_ela (bool): If True, compute ELA and concatenate as extra
            channels (resulting in a 6-channel tensor).
        class_dirs (Sequence[str] or None): Class folders in label order.
            Detected from the folder layout when None.
    """

    def __init__(
        self,
        root_dir=DEFAULT_DATA_DIR,
        split="train",
        transform=None,
        ela_transform=None,
        use_ela=True,
        class_dirs=None,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.ela_transform = ela_transform
        self.use_ela = use_ela
        self.class_dirs = tuple(class_dirs or detect_class_dirs(root_dir, split))
        self.num_outputs = num_outputs_for(self.class_dirs)

        # Collect (image_path, label) pairs
        self.samples = []
        split_dir = os.path.join(root_dir, split)
        for label, class_dir in enumerate(self.class_dirs):
            folder = os.path.join(split_dir, class_dir)
            if not os.path.isdir(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                if os.path.splitext(fname)[1].lower() in ALLOWED_EXTENSIONS:
                    self.samples.append((os.path.join(folder, fname), label))

        if len(self.samples) == 0:
            print(f"⚠ No images found in {split_dir}. Check directory structure.")

        counts = "  |  ".join(
            f"{name}: {sum(1 for _, lbl in self.samples if lbl == i):,}"
            for i, name in enumerate(self.class_dirs)
        )
        print(f"📂 [{split.upper():5s}] Loaded {len(self.samples):,} images  ({counts})")

    # -----------------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    # -----------------------------------------------------------------
    def _load_sample(self, img_path):
        data = np.fromfile(img_path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if bgr is None:
            raise IOError(f"Could not decode image {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.transform:
            rgb_tensor = self.transform(image=rgb)["image"]  # (3, H, W) float32
        else:
            rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255.0)

        if not self.use_ela:
            return rgb_tensor

        ela_rgb = cv2.cvtColor(compute_ela(bgr), cv2.COLOR_BGR2RGB)
        if self.ela_transform:
            ela_tensor = self.ela_transform(image=ela_rgb)["image"]
        else:
            ela_tensor = torch.from_numpy(ela_rgb.transpose(2, 0, 1).astype("float32") / 255.0)

        # Concatenate RGB + ELA → 6-channel tensor
        return torch.cat([rgb_tensor, ela_tensor], dim=0)

    # -----------------------------------------------------------------
    def __getitem__(self, idx):
        """
        Load one sample and return ``(tensor, label)``.

        If the image at *idx* is corrupt, the next readable image is used
        (with *its own* label) so one bad file does not stop training.

        Raises:
            RuntimeError: If no readable image exists in the split.  No
                placeholder sample is ever returned, so the labels are never
                poisoned with fabricated data.
        """
        for attempt in range(len(self.samples)):
            actual_idx = (idx + attempt) % len(self.samples)
            img_path, label = self.samples[actual_idx]
            try:
                return self._load_sample(img_path), label
            except (IOError, ValueError, cv2.error) as exc:
                if attempt == 0:
                    print(f"⚠ Skipping corrupt image [{actual_idx}]: {img_path} — {exc}")

        raise RuntimeError(f"No readable images in split '{self.split}' of {self.root_dir}")


# =============================================================================
# DataLoaders factory
# =============================================================================

def get_dataloaders(
    root_dir=DEFAULT_DATA_DIR,
    batch_size=32,
    image_size=224,
    use_ela=True,
    num_workers=2,
):
    """
    Create train / valid / test DataLoaders with appropriate transforms.

    Args:
        root_dir (str): Dataset root directory.
        batch_size (int): Batch size for all loaders.
        image_size (int): Target image size (height = width).
        use_ela (bool): Whether to include ELA channels.
        num_workers (int): Number of parallel data-loading workers.

    Returns:
        dict: ``{"train", "valid", "test"}`` DataLoaders plus
            ``"class_dirs"`` and ``"num_outputs"`` (model head size).

    Raises:
        FileNotFoundError: If ``root_dir`` does not exist.
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {root_dir}. "
            "Pass --data_dir or set the DATASET_DIR environment variable."
        )

    class_dirs = detect_class_dirs(root_dir, "train")

    # Build transform pipelines
    train_tf = get_train_transforms(image_size)
    valid_tf = get_valid_transforms(image_size)
    ela_tf = get_ela_transforms(image_size) if use_ela else None

    common = dict(ela_transform=ela_tf, use_ela=use_ela, class_dirs=class_dirs)
    train_ds = DeepfakeDataset(root_dir, split="train", transform=train_tf, **common)
    valid_ds = DeepfakeDataset(root_dir, split="valid", transform=valid_tf, **common)
    test_ds = DeepfakeDataset(root_dir, split="test", transform=valid_tf, **common)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    print(
        f"\n📦 DataLoaders ready  —  "
        f"Train: {len(train_loader)} batches  |  "
        f"Valid: {len(valid_loader)} batches  |  "
        f"Test: {len(test_loader)} batches  "
        f"(batch_size={batch_size}, classes={list(class_dirs)})\n"
    )

    return {
        "train": train_loader,
        "valid": valid_loader,
        "test": test_loader,
        "class_dirs": class_dirs,
        "num_outputs": num_outputs_for(class_dirs),
    }


# =============================================================================
# Quick sanity check
# =============================================================================

if __name__ == "__main__":
    loaders = get_dataloaders(batch_size=4, use_ela=True, num_workers=0)

    images, labels = next(iter(loaders["train"]))
    print(f"✅ Batch tensor shape : {images.shape}")   # expect (4, 6, 224, 224)
    print(f"✅ Labels             : {labels.tolist()}")
    print(f"✅ Tensor dtype       : {images.dtype}")
    print(f"✅ Value range        : [{images.min():.3f}, {images.max():.3f}]")
