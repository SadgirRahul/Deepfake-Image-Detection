"""
Model inference and image processing for the deepfake detector.

This module holds everything that needs PyTorch and OpenCV: the
:class:`DeepfakePredictor`, the forensic maps behind the decision layer, and
the heatmap overlay.  The validation rules, the category decision and the
user-facing result format live in ``src/predict.py``, which imports this
module only when a predictor is actually needed.

Import the predictor from ``src.predict`` (``from src.predict import
DeepfakePredictor``); both names refer to the same class.
"""

import os
import time

import cv2
import numpy as np
import torch

from src.categories import BINARY_HEAD, CATEGORIES
from src.features import compute_ela, compute_fft_spectrum, compute_edge_map
from src.model import categorize_probabilities, load_detector
from src.paths import DEFAULT_MODEL_PATH
from src.predict import (
    CORRUPTED_IMAGE_MESSAGE,
    MAX_PIXELS,
    UNSUPPORTED_FORMAT_MESSAGE,
    ImageValidationError,
    build_result,
    classify_fake_probability,
    reject,
    validate_image_file,
)
from src.transforms import get_valid_transforms, get_ela_transforms

_GRID = 8


# =============================================================================
# In-memory input validation (FR-2 camera frames, Gradio arrays)
# =============================================================================

def validate_image_array(image):
    """Validate an RGB/RGBA/grayscale uint8 array and return it as BGR."""
    if image.size == 0 or image.ndim not in (2, 3):
        reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, shape=image.shape)
    if image.dtype != np.uint8:
        reject("UNSUPPORTED_FORMAT", UNSUPPORTED_FORMAT_MESSAGE, dtype=image.dtype)
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        reject("FILE_TOO_LARGE", UNSUPPORTED_FORMAT_MESSAGE, shape=image.shape)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    reject("CORRUPTED_IMAGE", CORRUPTED_IMAGE_MESSAGE, shape=image.shape)
    return None  # unreachable


# =============================================================================
# Forensic maps (decision layer and FR-6 heatmap)
# =============================================================================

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


def describe_region(anomaly_map):
    """Return a phrase such as 'the upper left' for the strongest 3×3 cell."""
    cells = cv2.resize(anomaly_map.astype(np.float32), (3, 3), interpolation=cv2.INTER_AREA)
    row, col = divmod(int(np.argmax(cells)), cells.shape[1])
    vertical = ("upper", "middle", "lower")[row]
    horizontal = ("left", "center", "right")[col]
    if vertical == "middle" and horizontal == "center":
        return "the center"
    if vertical == "middle":
        return f"the {horizontal} side"
    return f"the {vertical} {horizontal}"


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
            bgr = validate_image_array(image_input)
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
            dict: The result described in :func:`src.predict.build_result`,
                plus ``"visualizations"`` (``heatmap``, ``anomaly_map``,
                ``ela``, ``fft``, ``edges``, ``gradcam``) when requested.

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

        result = build_result(
            category=category,
            confidence=confidence,
            prob_fake=prob_fake,
            localization=localization,
            region=describe_region(spatial),
            class_probabilities=class_probs,
        )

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
