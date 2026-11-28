"""
Deepfake Detection Model — EfficientNet-B0 with Custom Head
=============================================================

Uses a pretrained EfficientNet-B0 backbone as a feature extractor,
with a modified first convolution layer (6 input channels when ELA
is enabled) and a custom classification head.

Classification head (FR-4)
--------------------------
The default head has 4 outputs, one per required category::

    0 "Likely Real" | 1 "Likely AI-Generated" | 2 "Likely Edited" | 3 "Result Unclear"

and is trained with CrossEntropyLoss on a dataset laid out with one folder
per category (see ``src/dataset.py``).  Softmax gives the confidence; when
the top probability is below 60 % the result falls back to "Result Unclear"
(FR-5 / NFR-6).

The checkpoint shipped in ``models/best_model.pth`` was trained on a binary
real/fake dataset, so it has a 1-output head (``BINARY_HEAD``).  It is still
supported: ``load_detector`` reads the head size from the checkpoint, and
``src.predict`` turns its sigmoid fake-probability into one of the four
categories with a forensic decision layer.

Architecture::

    Input (3 or 6 channels)
        │
        ▼
    EfficientNet-B0 Backbone (pretrained, partially frozen)
        │  1280-dim feature vector
        ▼
    AdaptiveAvgPool2d(1)
        │
        ▼
    Dropout(0.3) → Linear(1280, 512) → BatchNorm → ReLU
        │
        ▼
    Dropout(0.3) → Linear(512, num_classes)   →  raw logits
        │
        ▼
    CrossEntropyLoss / Softmax   (4-class head)
    BCEWithLogitsLoss / Sigmoid  (legacy 1-output binary head)
"""

import os

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

# FR-4: the four categories, in head-output order.
CATEGORIES = ("Likely Real", "Likely AI-Generated", "Likely Edited", "Result Unclear")
UNCLEAR_CATEGORY = CATEGORIES[3]

# FR-5 / NFR-6: below this confidence the result is always "Result Unclear".
CONFIDENCE_THRESHOLD = 0.60

BINARY_HEAD = 1
MULTICLASS_HEAD = len(CATEGORIES)


class ModelLoadError(RuntimeError):
    """Raised when model weights are missing, corrupted or incompatible."""


class DeepfakeDetector(nn.Module):
    """
    Deepfake classifier built on EfficientNet-B0.

    Args:
        num_classes (int): Number of output units.  4 (default) for the
            FR-4 categories with CrossEntropyLoss, or 1 for the legacy
            binary real/fake head trained with BCEWithLogitsLoss.
        use_ela (bool): If True, the first conv layer accepts 6 channels
            (RGB + ELA).  If False, standard 3-channel RGB input.
        pretrained (bool): Whether to load ImageNet-pretrained weights
            for the backbone.
    """

    def __init__(self, num_classes=4, use_ela=True, pretrained=True):
        super().__init__()
        if num_classes not in (BINARY_HEAD, MULTICLASS_HEAD):
            raise ValueError(
                f"num_classes must be {BINARY_HEAD} (binary) or "
                f"{MULTICLASS_HEAD} (four categories), got {num_classes}"
            )
        self.num_classes = num_classes
        self.use_ela = use_ela

        # ------------------------------------------------------------------
        # Load pretrained EfficientNet-B0
        # ------------------------------------------------------------------
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base_model = models.efficientnet_b0(weights=weights)

        # ------------------------------------------------------------------
        # Modify first conv layer for 6-channel input (RGB + ELA)
        # ------------------------------------------------------------------
        if use_ela:
            original_conv = base_model.features[0][0]  # Conv2d(3, 32, ...)
            new_conv = nn.Conv2d(
                in_channels=6,
                out_channels=original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias is not None,
            )

            with torch.no_grad():
                # Copy pretrained RGB weights to the first 3 channels
                new_conv.weight[:, :3, :, :] = original_conv.weight.clone()
                # Initialize ELA channels by copying RGB weights
                # (gives ELA channels a reasonable starting point)
                new_conv.weight[:, 3:, :, :] = original_conv.weight.clone()
                if original_conv.bias is not None:
                    new_conv.bias = nn.Parameter(original_conv.bias.clone())

            base_model.features[0][0] = new_conv

        # ------------------------------------------------------------------
        # Extract backbone (feature extractor)
        # ------------------------------------------------------------------
        self.backbone = base_model.features  # all convolutional blocks
        self.pool = nn.AdaptiveAvgPool2d(1)

        # ------------------------------------------------------------------
        # Custom classifier head
        # ------------------------------------------------------------------
        # EfficientNet-B0 outputs 1280-dimensional feature vectors
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    # -----------------------------------------------------------------
    def forward(self, x):
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor of shape ``(B, C, H, W)`` where
                C is 3 (RGB) or 6 (RGB + ELA).

        Returns:
            Tensor: Raw logits of shape ``(B, num_classes)``.  Training
                losses expect logits; use :meth:`predict_proba` for
                probabilities.
        """
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)  # (B, 1280)
        x = self.classifier(x)
        return x

    # -----------------------------------------------------------------
    def predict_proba(self, x):
        """
        Class probabilities for confidence reporting (FR-5).

        Returns:
            Tensor: ``(B, 1)`` fake-probability (sigmoid) for the binary
                head, or ``(B, 4)`` category probabilities (softmax).
        """
        logits = self.forward(x)
        if self.num_classes == BINARY_HEAD:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=1)

    # -----------------------------------------------------------------
    def freeze_backbone(self):
        """Freeze all backbone parameters (for Phase-1 head-only training)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("❄️  Backbone frozen — only classifier head is trainable.")

    # -----------------------------------------------------------------
    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters (for Phase-2 fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("🔥 Backbone unfrozen — full network is trainable.")


# =============================================================================
# Category decision for the 4-class head
# =============================================================================

def categorize_probabilities(probabilities):
    """
    Pick the FR-4 category from 4-class softmax probabilities.

    Args:
        probabilities (Sequence[float]): One probability per entry in
            ``CATEGORIES``.

    Returns:
        tuple: ``(category, confidence)`` with confidence in ``[0, 1]``.
            Falls back to "Result Unclear" when the top probability is
            below ``CONFIDENCE_THRESHOLD``.
    """
    probs = [float(p) for p in probabilities]
    if len(probs) != MULTICLASS_HEAD:
        raise ValueError(f"Expected {MULTICLASS_HEAD} probabilities, got {len(probs)}")
    best = max(range(MULTICLASS_HEAD), key=probs.__getitem__)
    confidence = probs[best]
    if confidence < CONFIDENCE_THRESHOLD:
        return "Result Unclear", confidence
    return CATEGORIES[best], confidence


# =============================================================================
# Loading & factory helpers
# =============================================================================

def num_classes_from_state_dict(state_dict):
    """Infer the head size (1 or 4) from a saved state dict."""
    weight = state_dict.get("classifier.5.weight")
    if weight is None:
        raise ModelLoadError("Checkpoint has no classifier head (classifier.5.weight).")
    return int(weight.shape[0])


def load_detector(model_path, use_ela=True, device="cpu"):
    """
    Load trained weights safely and return an eval-mode model.

    Uses ``torch.load(..., weights_only=True)`` so a malicious checkpoint
    cannot execute code, and reads the head size from the checkpoint so both
    the legacy binary model and a 4-class model load.

    Raises:
        ModelLoadError: If the file is missing, corrupted or incompatible.
    """
    if not model_path or not os.path.isfile(model_path):
        raise ModelLoadError(
            f"Model weights not found at '{model_path}'. "
            "Train a model or set MODEL_PATH to a trained .pth file."
        )
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - torch raises many types (UnpicklingError, IndexError, ...) for corrupt files
        raise ModelLoadError(
            f"Model weights at '{model_path}' are corrupted or unreadable: {exc}"
        ) from exc
    if not isinstance(state_dict, dict):
        raise ModelLoadError(f"'{model_path}' does not contain a state dict.")

    num_classes = num_classes_from_state_dict(state_dict)
    model = DeepfakeDetector(num_classes=num_classes, use_ela=use_ela, pretrained=False)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise ModelLoadError(
            f"Model weights at '{model_path}' do not match the architecture "
            f"(use_ela={use_ela}, num_classes={num_classes}): {exc}"
        ) from exc
    model.to(device)
    model.eval()
    return model


def get_model(num_classes=MULTICLASS_HEAD, use_ela=True, pretrained=True, device="cpu"):
    """
    Create a DeepfakeDetector and move it to the specified device.

    Args:
        num_classes (int): 4 for the FR-4 categories, 1 for binary real/fake.
        use_ela (bool): Enable 6-channel input (RGB + ELA).
        pretrained (bool): Load ImageNet weights.
        device (str): Target device (``"cpu"`` or ``"cuda"``).

    Returns:
        DeepfakeDetector: The model on the requested device.
    """
    model = DeepfakeDetector(
        num_classes=num_classes,
        use_ela=use_ela,
        pretrained=pretrained,
    )
    model = model.to(device)

    # Print parameter summary
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"🧠 Model created  —  "
        f"Total params: {total:,}  |  Trainable: {trainable:,}  |  "
        f"Device: {device}  |  ELA: {use_ela}  |  Outputs: {num_classes}"
    )

    return model


# =============================================================================
# Quick check
# =============================================================================

def main():
    """Quick shape check of the model heads."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Four-category head with ELA (6-channel)
    model = get_model(use_ela=True, device=device)
    model.eval()
    dummy = torch.randn(2, 6, 224, 224).to(device)
    probs = model.predict_proba(dummy)
    print(f"✅ ELA mode  — Input: {dummy.shape} → Probabilities: {probs.shape}")
    print(f"   Example category: {categorize_probabilities(probs[0].tolist())}")

    # Legacy binary head without ELA (3-channel)
    model_rgb = get_model(num_classes=BINARY_HEAD, use_ela=False, device=device)
    model_rgb.eval()
    dummy_rgb = torch.randn(2, 3, 224, 224).to(device)
    out_rgb = model_rgb.predict_proba(dummy_rgb)
    print(f"✅ RGB mode  — Input: {dummy_rgb.shape} → Output: {out_rgb.shape}")


if __name__ == "__main__":
    main()
