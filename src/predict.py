"""
Single-Image Prediction Pipeline for Deepfake Detection
=========================================================

Loads the trained model and provides one API used by the CLI, the Gradio
app and the MERN backend:

* **Validation (FR-9, NFR-5)**: JPEG / PNG / WebP only, at most 10 MB,
  must decode as an image.  Failures raise :class:`ImageValidationError`
  and are logged without any image content.
* **Classification (FR-4, FR-5, NFR-6)**: exactly one of
  "Likely Real", "Likely AI-Generated", "Likely Edited" or "Result Unclear",
  with a 0-100 % confidence.  Confidence below 60 % is always
  "Result Unclear".
* **Explanation (FR-6)**: a heatmap overlay where red intensity follows the
  per-pixel anomaly probability, plus a plain-language explanation.

How the four categories are decided
-----------------------------------
A checkpoint with a 4-output head (see ``src/model.py``) is used directly:
softmax, then the 60 % fallback.

The shipped checkpoint is binary (real vs. fake).  For it, a decision layer
turns the model's fake-probability into a category:

1. confidence = max(p_fake, 1 - p_fake); below 60 % → "Result Unclear".
2. p_fake < 0.5 → "Likely Real".
3. Otherwise the Error Level Analysis map decides *how* the image was
   manipulated: if the compression anomalies are concentrated in a few
   regions (localization score ≥ ``EDIT_LOCALIZATION_THRESHOLD``) it is
   "Likely Edited", if they are spread over the whole frame it is
   "Likely AI-Generated".

Step 3 is a forensic heuristic, not a trained classifier; train a 4-class
head on labelled data to replace it.

Usage::

    from src.predict import DeepfakePredictor
    predictor = DeepfakePredictor()
    result = predictor.analyze("path/to/image.jpg")

    python -m src.predict --image path/to/image.jpg
"""

import argparse
import logging
import os
import time

import cv2
import numpy as np
import torch

from src.features import compute_ela, compute_fft_spectrum, compute_edge_map
from src.model import (
    BINARY_HEAD,
    CATEGORIES,
    CONFIDENCE_THRESHOLD,
    ModelLoadError,
    categorize_probabilities,
    load_detector,
)
from src.paths import DEFAULT_MODEL_PATH
from src.transforms import get_valid_transforms, get_ela_transforms

__all__ = [
    "DeepfakePredictor",
    "ImageValidationError",
    "ModelLoadError",
    "UNSUPPORTED_FORMAT_MESSAGE",
    "validate_image_file",
    "classify_fake_probability",
]

logger = logging.getLogger("deepfake.validation")

# =============================================================================
# Input validation (FR-1, FR-9, NFR-5)
# =============================================================================

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
# In-memory arrays (e.g. webcam frames) have no file size; cap the resolution.
MAX_PIXELS = 50_000_000
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

UNSUPPORTED_FORMAT_MESSAGE = (
    "Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB."
)
CORRUPTED_IMAGE_MESSAGE = (
    "This file could not be read as an image. It may be corrupted. "
    "Please upload JPEG, PNG, or WebP images under 10 MB."
)


class ImageValidationError(ValueError):
    """
    Raised when an input image is rejected.

    Attributes:
        code (str): Machine-readable reason, e.g. ``"UNSUPPORTED_FORMAT"``,
            ``"FILE_TOO_LARGE"``, ``"CORRUPTED_IMAGE"``, ``"FILE_NOT_FOUND"``.
        user_message (str): Message safe to show to the user.
    """

    def __init__(self, code, user_message):
        super().__init__(user_message)
        self.code = code
        self.user_message = user_message


def _detect_format(header):
    """Return 'jpeg', 'png', 'webp' or None from the file's magic bytes."""
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    return None


def _reject(code, message, **details):
    """Log a validation failure (metadata only, never content) and raise."""
    logger.warning("image_validation_failed code=%s %s", code,
                   " ".join(f"{k}={v}" for k, v in details.items()))
    raise ImageValidationError(code, message)


def validate_image_file(path):
    """
    Validate an uploaded file and decode it.

    Checks, in order: existence, extension, size (≤ 10 MB), magic bytes
    (the content really is JPEG / PNG / WebP) and that it decodes.

    Returns:
        np.ndarray: The decoded image (BGR, uint8).

    Raises:
        ImageValidationError: With the FR-9 message for format / size
            problems, or a corruption message if decoding fails.
    """
    path = os.fspath(path)
    extension = os.path.splitext(path)[1].lower()

    if not os.path.isfile(path):
        _reject("FILE_NOT_FOUND", "The selected file could not be found.", extension=extension)

    size = os.path.getsize(path)
    if extension not in ALLOWED_EXTENSIONS:
        _reject("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE, extension=extension, size=size)
    if size == 0:
        _reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, extension=extension, size=size)
    if size > MAX_FILE_SIZE_BYTES:
        _reject("FILE_TOO_LARGE", UNSUPPORTED_FORMAT_MESSAGE, extension=extension, size=size)

    data = np.fromfile(path, dtype=np.uint8)
    if _detect_format(data[:12].tobytes()) is None:
        _reject("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE, extension=extension, size=size)

    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        _reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, extension=extension, size=size)
    return bgr


def _validate_array(image):
    """Validate an in-memory RGB/RGBA/grayscale array and return BGR uint8."""
    if image.size == 0 or image.ndim not in (2, 3):
        _reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, shape=image.shape)
    if image.dtype != np.uint8:
        _reject("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE, dtype=image.dtype)
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        _reject("FILE_TOO_LARGE", UNSUPPORTED_FORMAT_MESSAGE, shape=image.shape)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    _reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, shape=image.shape)
    return None  # unreachable


# =============================================================================
# Decision layer for the binary checkpoint (FR-4, FR-5, NFR-6)
# =============================================================================

# Share of ELA energy in the top 1/8 of grid cells above which the
# manipulation counts as localized (an edit) rather than global (generated).
# A perfectly even map scores 0.125.
EDIT_LOCALIZATION_THRESHOLD = 0.35
_GRID = 8


def localization_score(ela_bgr):
    """
    How concentrated the ELA anomalies are, in ``[0.125, 1]``.

    The ELA map is split into an 8×8 grid; the score is the share of total
    error energy in the 8 strongest cells.
    """
    gray = cv2.cvtColor(ela_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cells = cv2.resize(gray, (_GRID, _GRID), interpolation=cv2.INTER_AREA).ravel()
    total = float(cells.sum())
    if total <= 1e-6:
        return 1.0 / _GRID
    top = np.sort(cells)[-_GRID:]
    return float(top.sum() / total)


def classify_fake_probability(prob_fake, localization):
    """
    Map the binary model's fake-probability to an FR-4 category.

    Returns:
        tuple: ``(category, confidence)``, confidence in ``[0, 1]``.
    """
    confidence = max(prob_fake, 1.0 - prob_fake)
    if confidence < CONFIDENCE_THRESHOLD:
        return "Result Unclear", confidence
    if prob_fake < 0.5:
        return "Likely Real", confidence
    if localization >= EDIT_LOCALIZATION_THRESHOLD:
        return "Likely Edited", confidence
    return "Likely AI-Generated", confidence


# =============================================================================
# Plain-language explanation (FR-6)
# =============================================================================

CATEGORY_SUMMARIES = {
    "Likely Real": (
        "We did not find clear signs that this picture was made by AI or edited. "
        "Its texture and compression look consistent across the whole image."
    ),
    "Likely AI-Generated": (
        "This picture shows patterns that are common in images made by AI image "
        "generators. The unusual patterns are spread across the whole picture "
        "rather than in one spot."
    ),
    "Likely Edited": (
        "Part of this picture looks different from the rest, which often happens "
        "when an area has been changed, retouched or pasted in."
    ),
    "Result Unclear": (
        "We could not reach a confident answer for this picture. This can happen "
        "with small, blurry, heavily compressed or screenshot images."
    ),
}

DISCLAIMER = "This is an automated estimate, not proof. Check important images with other sources too."


def describe_region(anomaly_map):
    """Return a phrase such as 'the upper left' for the strongest 3×3 cell."""
    cells = cv2.resize(anomaly_map.astype(np.float32), (3, 3), interpolation=cv2.INTER_AREA)
    row, col = np.unravel_index(int(np.argmax(cells)), cells.shape)
    vertical = ("upper", "middle", "lower")[row]
    horizontal = ("left", "center", "right")[col]
    if vertical == "middle" and horizontal == "center":
        return "the center"
    if vertical == "middle":
        return f"the {horizontal} side"
    return f"the {vertical} {horizontal}"


def build_explanation(category, confidence_pct, region):
    """Compose the plain-language explanation shown to users."""
    parts = [CATEGORY_SUMMARIES[category]]
    if category == "Likely Edited":
        parts.append(f"The strongest signs are around {region} of the image (shown in red).")
    elif category == "Likely AI-Generated":
        parts.append(f"Red areas on the heatmap show where the signs are strongest, mainly {region}.")
    elif category == "Result Unclear":
        parts.append(
            f"The system was only {confidence_pct:.0f}% sure, and it needs at least "
            f"{CONFIDENCE_THRESHOLD * 100:.0f}% to give an answer. Try the original, "
            "full-quality version of the image."
        )
    if category != "Result Unclear":
        parts.append(f"The system is {confidence_pct:.0f}% confident in this result.")
    parts.append(DISCLAIMER)
    return " ".join(parts)


def build_heatmap_overlay(rgb, anomaly_map, max_alpha=0.75):
    """
    Overlay red on ``rgb`` with intensity proportional to ``anomaly_map``.

    Args:
        rgb (np.ndarray): RGB uint8 image.
        anomaly_map (np.ndarray): Per-pixel anomaly probability in ``[0, 1]``.

    Returns:
        np.ndarray: RGB uint8 overlay.
    """
    h, w = rgb.shape[:2]
    alpha = cv2.resize(anomaly_map.astype(np.float32), (w, h))[..., None] * max_alpha
    red = np.zeros_like(rgb, dtype=np.float32)
    red[..., 0] = 255.0
    blended = rgb.astype(np.float32) * (1.0 - alpha) + red * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _normalize01(arr):
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= 1e-6:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


# =============================================================================
# Predictor
# =============================================================================

class DeepfakePredictor:
    """
    End-to-end predictor for deepfake detection.

    Args:
        model_path (str or None): Saved weights (``.pth``).  Defaults to the
            ``MODEL_PATH`` env var or ``<repo>/models/best_model.pth``.
        device (str or None): Target device.  Auto-detects if None.
        use_ela (bool): Whether the model expects 6-channel (RGB+ELA) input.
        image_size (int): Expected input size for the model.

    Raises:
        ModelLoadError: If the weights are missing, corrupted or do not
            match the architecture (no silent fallback to random weights).
    """

    # Longest side of the images returned for display.
    display_size = 512

    def __init__(self, model_path=None, device=None, use_ela=True, image_size=224):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_ela = use_ela
        self.image_size = image_size
        self.model_path = model_path or DEFAULT_MODEL_PATH

        self.model = load_detector(self.model_path, use_ela=use_ela, device=self.device)
        self.num_classes = self.model.num_classes

        self.rgb_transform = get_valid_transforms(image_size)
        self.ela_transform = get_ela_transforms(image_size) if use_ela else None

    # -----------------------------------------------------------------
    def _load_rgb(self, image_input):
        """
        Validate the input and return ``(rgb, bgr)`` uint8 arrays.

        Args:
            image_input: File path (str / PathLike) or numpy array (RGB,
                RGBA or grayscale, e.g. from Gradio).

        Raises:
            ImageValidationError: If the input is rejected.
        """
        if isinstance(image_input, (str, os.PathLike)):
            bgr = validate_image_file(image_input)
        elif isinstance(image_input, np.ndarray):
            bgr = _validate_array(image_input)
        else:
            raise ImageValidationError("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bgr

    # -----------------------------------------------------------------
    def _build_tensor(self, rgb, ela_bgr):
        rgb_tensor = self.rgb_transform(image=rgb)["image"]
        if self.use_ela:
            ela_rgb = cv2.cvtColor(ela_bgr, cv2.COLOR_BGR2RGB)
            ela_tensor = self.ela_transform(image=ela_rgb)["image"]
            tensor = torch.cat([rgb_tensor, ela_tensor], dim=0)
        else:
            tensor = rgb_tensor
        return tensor.unsqueeze(0).to(self.device)

    # -----------------------------------------------------------------
    def _classify(self, input_tensor, ela_bgr):
        """Run the model and decide the category."""
        with torch.no_grad():
            probs = self.model.predict_proba(input_tensor)[0].cpu().tolist()

        localization = localization_score(ela_bgr)
        if self.num_classes == BINARY_HEAD:
            prob_fake = float(probs[0])
            category, confidence = classify_fake_probability(prob_fake, localization)
            class_probabilities = None
        else:
            category, confidence = categorize_probabilities(probs)
            # Probability that the image is manipulated in any way.
            prob_fake = float(probs[1] + probs[2])
            class_probabilities = {
                name: round(float(p) * 100, 2)
                for name, p in zip(CATEGORIES, probs)
            }
        return category, confidence, prob_fake, localization, class_probabilities

    # -----------------------------------------------------------------
    def _gradcam_map(self, input_tensor):
        """Grad-CAM attention in ``[0, 1]`` at model resolution, or None."""
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.model_targets import (
                BinaryClassifierOutputTarget,
                ClassifierOutputTarget,
            )
        except ImportError:
            return None

        if self.num_classes == BINARY_HEAD:
            target = BinaryClassifierOutputTarget(1)
        else:
            with torch.no_grad():
                logits = self.model(input_tensor)[0]
            # Explain the strongest manipulation class (AI-generated or edited).
            target = ClassifierOutputTarget(1 if logits[1] >= logits[2] else 2)

        with GradCAM(model=self.model, target_layers=[self.model.backbone[-1]]) as cam:
            return cam(input_tensor=input_tensor, targets=[target])[0]

    # -----------------------------------------------------------------
    def _display_rgb(self, rgb):
        h, w = rgb.shape[:2]
        scale = self.display_size / max(h, w)
        if scale >= 1:
            return rgb
        return cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # -----------------------------------------------------------------
    def analyze(self, image_input, include_visualizations=True):
        """
        Validate, classify and explain one image.

        Returns:
            dict::

                {
                    "category": "Likely Edited",       # one of the 4 FR-4 labels
                    "label": "Likely Edited",          # alias of category
                    "confidence": 87.4,                # % confidence in category
                    "probability": 0.874,              # P(manipulated)
                    "real_pct": 12.6, "fake_pct": 87.4,
                    "is_fake": True,
                    "localization_score": 0.52,
                    "suspicious_region": "the upper left",
                    "plain_language_explanation": "...",
                    "class_probabilities": {...} | None,  # 4-class head only
                    "inference_time_ms": 812.0,
                    "visualizations": {                # if requested
                        "heatmap", "anomaly_map", "ela", "fft", "edges", "gradcam"
                    },
                }

        Raises:
            ImageValidationError: If the input is rejected.
        """
        start = time.perf_counter()
        rgb, bgr = self._load_rgb(image_input)
        ela_bgr = compute_ela(bgr)
        input_tensor = self._build_tensor(rgb, ela_bgr)

        category, confidence, prob_fake, localization, class_probs = self._classify(input_tensor, ela_bgr)

        # Anomaly map: where the forensic signal is, scaled by how likely the
        # image is manipulated, so a likely-real image shows only faint red.
        ela_gray = cv2.cvtColor(ela_bgr, cv2.COLOR_BGR2GRAY)
        ela_map = _normalize01(cv2.GaussianBlur(ela_gray, (0, 0), sigmaX=max(3, ela_gray.shape[1] / 100)))
        ela_map = cv2.resize(ela_map, (self.image_size, self.image_size))
        cam_map = self._gradcam_map(input_tensor) if include_visualizations else None
        spatial = ela_map if cam_map is None else _normalize01(0.5 * ela_map + 0.5 * cam_map)
        anomaly_map = np.clip(spatial * prob_fake, 0.0, 1.0)

        confidence_pct = round(confidence * 100, 2)
        region = describe_region(spatial)
        result = {
            "category": category,
            "label": category,
            "confidence": confidence_pct,
            "probability": round(prob_fake, 4),
            "real_pct": round((1 - prob_fake) * 100, 2),
            "fake_pct": round(prob_fake * 100, 2),
            "is_fake": category in ("Likely AI-Generated", "Likely Edited"),
            "localization_score": round(localization, 4),
            "suspicious_region": region,
            "plain_language_explanation": build_explanation(category, confidence_pct, region),
            "class_probabilities": class_probs,
            "confidence_threshold": CONFIDENCE_THRESHOLD * 100,
        }

        if include_visualizations:
            display = self._display_rgb(rgb)
            size = (display.shape[1], display.shape[0])
            result["visualizations"] = {
                "heatmap": build_heatmap_overlay(display, anomaly_map),
                "anomaly_map": (cv2.resize(anomaly_map, size) * 255).astype(np.uint8),
                "ela": cv2.cvtColor(cv2.resize(ela_bgr, size), cv2.COLOR_BGR2RGB),
                "fft": cv2.cvtColor(cv2.resize(compute_fft_spectrum(bgr), size), cv2.COLOR_GRAY2RGB),
                "edges": cv2.cvtColor(cv2.resize(compute_edge_map(bgr), size), cv2.COLOR_GRAY2RGB),
                "gradcam": (
                    build_heatmap_overlay(display, cam_map) if cam_map is not None else None
                ),
            }

        result["inference_time_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    # -----------------------------------------------------------------
    def predict(self, image_input):
        """Classify an image without building visualizations (see :meth:`analyze`)."""
        return self.analyze(image_input, include_visualizations=False)

    # -----------------------------------------------------------------
    def get_feature_visualizations(self, image_input):
        """Return ``{"ela", "fft", "edges"}`` RGB uint8 maps at model size."""
        _, bgr = self._load_rgb(image_input)
        size = (self.image_size, self.image_size)
        return {
            "ela": cv2.cvtColor(cv2.resize(compute_ela(bgr), size), cv2.COLOR_BGR2RGB),
            "fft": cv2.cvtColor(cv2.resize(compute_fft_spectrum(bgr), size), cv2.COLOR_GRAY2RGB),
            "edges": cv2.cvtColor(cv2.resize(compute_edge_map(bgr), size), cv2.COLOR_GRAY2RGB),
        }

    # -----------------------------------------------------------------
    def get_gradcam(self, image_input):
        """
        Grad-CAM overlay (RGB uint8, model size), or the resized original if
        pytorch-grad-cam is not installed.
        """
        rgb, bgr = self._load_rgb(image_input)
        input_tensor = self._build_tensor(rgb, compute_ela(bgr))
        rgb_resized = cv2.resize(rgb, (self.image_size, self.image_size))
        cam_map = self._gradcam_map(input_tensor)
        if cam_map is None:
            return rgb_resized
        return build_heatmap_overlay(rgb_resized, cam_map)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Classify an image as Likely Real / AI-Generated / Edited.")
    parser.add_argument("--image", required=True, help="Path to a JPEG, PNG or WebP image")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--no_ela", action="store_true")
    args = parser.parse_args()

    try:
        predictor = DeepfakePredictor(model_path=args.model_path, use_ela=not args.no_ela)
        result = predictor.predict(args.image)
    except (ModelLoadError, ImageValidationError) as exc:
        raise SystemExit(f"❌ {exc}") from exc

    print("\n" + "=" * 40)
    print("🔍 PREDICTION RESULT")
    print("=" * 40)
    print(f"  Result     : {result['category']}")
    print(f"  Confidence : {result['confidence']}%")
    print(f"  P(Fake)    : {result['probability']}")
    print(f"  Time       : {result['inference_time_ms']} ms")
    print(f"\n  {result['plain_language_explanation']}")
    print("=" * 40)


if __name__ == "__main__":
    main()
