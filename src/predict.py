"""
Single-Image Prediction Pipeline for Deepfake Detection
=========================================================

The one API used by the CLI, the Gradio app and the MERN backend:

* **Validation (FR-9, NFR-5)**: JPEG / PNG / WebP only, at most 10 MB,
  must decode as an image.  Failures raise :class:`ImageValidationError`
  and are logged without any image content.
* **Classification (FR-4, FR-5, NFR-6)**: exactly one of
  "Likely Real", "Likely AI-Generated", "Likely Edited" or "Result Unclear",
  with a 0-100 % confidence.  Confidence below 60 % is always
  "Result Unclear".
* **Explanation (FR-6)**: a heatmap overlay where red intensity follows the
  per-pixel anomaly probability, plus a plain-language explanation.

This module needs only the Python standard library: the validation rules,
the category decision and the result format can be used (and tested)
without PyTorch or OpenCV.  OpenCV is loaded only to decode an image, and
:class:`DeepfakePredictor` (in ``src/inference.py``) is loaded the first time
it is accessed.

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

from src.categories import CONFIDENCE_THRESHOLD, ModelLoadError
from src.paths import DEFAULT_MODEL_PATH

__all__ = [
    "DeepfakePredictor",
    "ImageValidationError",
    "ModelLoadError",
    "UNSUPPORTED_FORMAT_MESSAGE",
    "validate_image_file",
    "classify_fake_probability",
    "build_explanation",
    "build_result",
]

logger = logging.getLogger("deepfake.validation")


def __getattr__(name):
    """Load the PyTorch-based predictor only when it is first used."""
    if name == "DeepfakePredictor":
        from src.inference import DeepfakePredictor
        return DeepfakePredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


def reject(code, message, **details):
    """Log a validation failure (metadata only, never content) and raise."""
    logger.warning("image_validation_failed code=%s %s", code,
                   " ".join(f"{k}={v}" for k, v in details.items()))
    raise ImageValidationError(code, message)


def check_image_file(path):
    """
    Check an uploaded file without decoding it, using the standard library.

    Checks, in order: extension, existence, size (≤ 10 MB) and magic bytes
    (the content really is JPEG / PNG / WebP).  A wrong type is reported
    before anything else, since no such file could be accepted.

    Returns:
        bytes: The file's content.

    Raises:
        ImageValidationError: With the FR-9 message for type / size problems.
    """
    path = os.fspath(path)
    extension = os.path.splitext(path)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        reject("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE, extension=extension)
    if not os.path.isfile(path):
        reject("FILE_NOT_FOUND", "The selected file could not be found.", extension=extension)

    size = os.path.getsize(path)
    if size == 0:
        reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, extension=extension, size=size)
    if size > MAX_FILE_SIZE_BYTES:
        reject("FILE_TOO_LARGE", UNSUPPORTED_FORMAT_MESSAGE, extension=extension, size=size)

    with open(path, "rb") as handle:
        data = handle.read()
    if _detect_format(data[:12]) is None:
        reject("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE, extension=extension, size=size)
    return data


def validate_image_file(path):
    """
    Validate an uploaded file and decode it.

    Runs :func:`check_image_file`, then decodes the image with OpenCV.

    Returns:
        np.ndarray: The decoded image (BGR, uint8).

    Raises:
        ImageValidationError: With the FR-9 message for format / size
            problems, or a corruption message if decoding fails.
    """
    data = check_image_file(path)

    import cv2
    import numpy as np

    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE,
               extension=os.path.splitext(os.fspath(path))[1].lower(), size=len(data))
    return bgr


# =============================================================================
# Decision layer for the binary checkpoint (FR-4, FR-5, NFR-6)
# =============================================================================

# Share of ELA energy in the top 1/8 of grid cells above which the
# manipulation counts as localized (an edit) rather than global (generated).
# A perfectly even map scores 0.125 (see src.inference.localization_score).
EDIT_LOCALIZATION_THRESHOLD = 0.35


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
# Plain-language explanation and result format (FR-5, FR-6)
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


def build_result(category, confidence, prob_fake, localization, region, class_probabilities=None):
    """
    The result returned to every client.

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
                "confidence_threshold": 60.0,
            }
    """
    confidence_pct = round(confidence * 100, 2)
    return {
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
        "class_probabilities": class_probabilities,
        "confidence_threshold": CONFIDENCE_THRESHOLD * 100,
    }


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Classify an image as Likely Real / AI-Generated / Edited.")
    parser.add_argument("--image", required=True, help="Path to a JPEG, PNG or WebP image")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--no_ela", action="store_true")
    args = parser.parse_args()

    # Under ``python -m src.predict`` this file runs as __main__, while
    # src.inference raises the classes of the importable ``src.predict``.
    from src import predict as api
    from src.inference import DeepfakePredictor

    try:
        predictor = DeepfakePredictor(model_path=args.model_path, use_ela=not args.no_ela)
        result = predictor.predict(args.image)
    except (ModelLoadError, api.ImageValidationError) as exc:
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
