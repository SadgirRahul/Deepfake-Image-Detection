"""
Computer Vision Feature Extraction for Deepfake Detection
==========================================================

This module implements forensic feature extraction techniques used to
distinguish real images from deepfake/manipulated images.

Techniques implemented:
    - Error Level Analysis (ELA)
    - Frequency Domain Analysis (2D FFT)
    - Edge Detection (Canny)
    - Local Binary Patterns (LBP) for texture analysis

All functions accept either a file path (str) or a NumPy array (BGR format)
as input, making them compatible with both disk-based and in-memory workflows.
"""

import os

import cv2
import numpy as np

try:
    from skimage.feature import local_binary_pattern as skimage_lbp
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("⚠ scikit-image not found. LBP will use a vectorised fallback implementation.")


# =============================================================================
# Helper: Flexible image loading
# =============================================================================

# FR-1 / FR-9: the same file rules and wording as src/predict.py, so feature
# extraction never processes a file the app would reject.
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
UNSUPPORTED_FORMAT_MESSAGE = "Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB."

def _load_image(image_input):
    """
    Load an image from a file path or accept a NumPy array directly.

    Files are decoded with ``cv2.imdecode`` from raw bytes, which handles
    JPEG, PNG and WebP and also works for non-ASCII paths on Windows.

    Args:
        image_input (str or np.ndarray): File path to an image, or a BGR
            NumPy array (as returned by cv2.imread).

    Returns:
        np.ndarray: The image in BGR format (uint8, 3 channels).

    Raises:
        TypeError: If the input is neither a path nor a NumPy array.
        FileNotFoundError: If the path does not exist.
        ValueError: If the file is not a JPEG / PNG / WebP under 10 MB (with
            the FR-9 message), or the file or array is empty, corrupted or
            not a 3-channel uint8 image.
    """
    if isinstance(image_input, np.ndarray):
        img = image_input
    elif isinstance(image_input, (str, os.PathLike)):
        path = os.fspath(image_input)
        if os.path.splitext(path)[1].lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(UNSUPPORTED_FORMAT_MESSAGE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image file not found: {path}")
        if os.path.getsize(path) > MAX_FILE_SIZE_BYTES:
            raise ValueError(UNSUPPORTED_FORMAT_MESSAGE)
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            raise ValueError(f"Image file is empty: {path}")
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"File is corrupted or not a supported image: {path}")
    else:
        raise TypeError(
            f"Expected a file path (str) or NumPy array, got {type(image_input)}"
        )

    if img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected a non-empty 3-channel BGR image, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got dtype {img.dtype}")
    return img.copy()


# =============================================================================
# 1. Error Level Analysis (ELA)
# =============================================================================

def compute_ela(image_input, quality=90):
    """
    Perform Error Level Analysis on an image.

    ELA works by re-saving the image at a known JPEG quality level and
    computing the pixel-wise difference between the original and the
    re-compressed version. Manipulated regions typically show higher
    error levels because they were compressed at a different quality.

    Args:
        image_input (str or np.ndarray): Path to the image file, or a BGR
            NumPy array.
        quality (int): JPEG re-compression quality (1-100). Default is 90.

    Returns:
        np.ndarray: The ELA difference image (BGR, uint8, same size as input).
            Pixel differences are scaled by 20x for visibility.

    Raises:
        FileNotFoundError: If the image path is invalid.
        ValueError: If quality is outside 1-100, the image is invalid, or it
            cannot be encoded to JPEG.
    """
    if not isinstance(quality, (int, np.integer)) or quality < 1 or quality > 100:
        raise ValueError(f"JPEG quality must be an integer in 1-100, got {quality!r}")

    original = _load_image(image_input)

    # Re-compress in memory as JPEG at the specified quality
    success, encoded = cv2.imencode(".jpg", original, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not success:
        raise ValueError("Failed to encode image to JPEG buffer.")

    # Decode the re-compressed image
    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if recompressed is None:
        raise ValueError("Failed to decode the re-compressed JPEG buffer.")

    # Compute absolute pixel-wise difference, scale by 20x for visibility
    diff = cv2.absdiff(original, recompressed)
    return np.clip(diff.astype(np.float32) * 20.0, 0, 255).astype(np.uint8)


# =============================================================================
# 2. Frequency Domain Analysis (2D FFT)
# =============================================================================

def compute_fft_spectrum(image_input):
    """
    Compute the 2D FFT magnitude spectrum of an image.

    GAN-generated images often exhibit distinct periodic patterns in the
    frequency domain that are absent in real camera captures. The magnitude
    spectrum can reveal these artifacts as unusual peaks or grid-like
    structures.

    Args:
        image_input (str or np.ndarray): Path to the image file, or a BGR
            NumPy array.

    Returns:
        np.ndarray: The log-magnitude FFT spectrum image (grayscale, uint8),
            with zero frequency centered.

    Raises:
        FileNotFoundError: If the image path is invalid.
        ValueError: If the image is invalid.
    """
    img = _load_image(image_input)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2D FFT with the zero-frequency component shifted to the centre
    f_shift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    spectrum = 20.0 * np.log(1.0 + np.abs(f_shift))

    # Normalize to 0-255 for display
    spectrum_min = spectrum.min()
    spectrum_max = spectrum.max()
    if spectrum_max - spectrum_min > 0:
        spectrum = (spectrum - spectrum_min) / (spectrum_max - spectrum_min) * 255.0
    else:
        spectrum = np.zeros_like(spectrum)

    return spectrum.astype(np.uint8)


# =============================================================================
# 3. Edge Detection (Canny)
# =============================================================================

def compute_edge_map(image_input):
    """
    Compute a Canny edge map of an image.

    Deepfakes often exhibit unnatural edge transitions, especially around
    face boundaries where the generated face meets the original background.
    Edge maps can highlight these blending artifacts.

    Args:
        image_input (str or np.ndarray): Path to the image file, or a BGR
            NumPy array.

    Returns:
        np.ndarray: Binary edge map (grayscale, uint8, values 0 or 255).

    Raises:
        FileNotFoundError: If the image path is invalid.
        ValueError: If the image is invalid.
    """
    img = _load_image(image_input)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Gaussian blur reduces noise before edge detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blurred, threshold1=50, threshold2=150)


# =============================================================================
# 4. Local Binary Patterns (LBP) — Texture Analysis
# =============================================================================

def compute_lbp(image_input, radius=3, n_points=24):
    """
    Compute Local Binary Pattern (LBP) texture descriptor of an image.

    LBP encodes local texture information by comparing each pixel with its
    circular neighbors. Deepfake faces often have unnaturally smooth skin
    textures or inconsistent micro-patterns that LBP can capture.

    Uses scikit-image's implementation if available, otherwise falls back
    to a vectorised NumPy implementation.

    Args:
        image_input (str or np.ndarray): Path to the image file, or a BGR
            NumPy array.
        radius (int): Radius of the circular LBP neighborhood. Default is 3.
        n_points (int): Number of neighbor points to sample. Default is 24.

    Returns:
        np.ndarray: LBP image (grayscale, uint8, normalized to 0-255).

    Raises:
        FileNotFoundError: If the image path is invalid.
        ValueError: If the image or the LBP parameters are invalid.
    """
    if radius < 1 or n_points < 1:
        raise ValueError("radius and n_points must be positive integers")

    img = _load_image(image_input)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if HAS_SKIMAGE:
        lbp = skimage_lbp(gray, n_points, radius, method="uniform")
    else:
        lbp = _manual_lbp(gray, radius, n_points)

    # Normalize to 0-255 for display
    lbp_min = lbp.min()
    lbp_max = lbp.max()
    if lbp_max - lbp_min > 0:
        lbp_normalized = (lbp - lbp_min) / (lbp_max - lbp_min) * 255.0
    else:
        lbp_normalized = np.zeros_like(lbp, dtype=np.float64)

    return lbp_normalized.astype(np.uint8)


def _manual_lbp(gray, radius, n_points):
    """
    Vectorised LBP fallback for when scikit-image is not available.

    For each of the ``n_points`` sampling positions on a circle of the given
    ``radius``, the whole image is compared with a shifted copy of itself in
    one NumPy operation, so the cost is ``O(n_points)`` array operations
    rather than a Python loop per pixel.

    Args:
        gray (np.ndarray): Grayscale image (uint8).
        radius (int): Radius of the circular neighborhood.
        n_points (int): Number of sampling points on the circle.

    Returns:
        np.ndarray: LBP result (float64, same shape as input); the border of
            width ``radius`` is zero.
    """
    rows, cols = gray.shape
    lbp = np.zeros((rows, cols), dtype=np.float64)
    if rows <= 2 * radius or cols <= 2 * radius:
        return lbp

    center = gray[radius:rows - radius, radius:cols - radius]
    codes = np.zeros(center.shape, dtype=np.float64)

    for k in range(n_points):
        angle = 2.0 * np.pi * k / n_points
        di = int(round(-radius * np.sin(angle)))
        dj = int(round(radius * np.cos(angle)))
        neighbor = gray[radius + di:rows - radius + di, radius + dj:cols - radius + dj]
        codes += (neighbor >= center) * float(1 << k)

    lbp[radius:rows - radius, radius:cols - radius] = codes
    return lbp


# =============================================================================
# 5. Combined Feature Extraction
# =============================================================================

def extract_all_features(image_input):
    """
    Extract all CV-based forensic features from a single image.

    Runs ELA, FFT spectrum, edge detection, and LBP analysis, returning
    all results in a dictionary for downstream consumption.  The image is
    loaded and validated once; if a single extractor fails on valid input
    its entry is ``None`` and the others are still returned.

    Args:
        image_input (str or np.ndarray): Path to the image file, or a BGR
            NumPy array.

    Returns:
        dict: A dictionary with keys:
            - "ela"   : ELA difference image (BGR, uint8)
            - "fft"   : FFT magnitude spectrum (grayscale, uint8)
            - "edges" : Canny edge map (grayscale, uint8)
            - "lbp"   : LBP texture image (grayscale, uint8)

    Raises:
        FileNotFoundError, TypeError, ValueError: If the input is not a
            readable image.
    """
    img = _load_image(image_input)

    extractors = {
        "ela": compute_ela,
        "fft": compute_fft_spectrum,
        "edges": compute_edge_map,
        "lbp": compute_lbp,
    }
    features = {}
    for name, extractor in extractors.items():
        try:
            features[name] = extractor(img)
        except (cv2.error, ValueError, MemoryError) as exc:
            print(f"⚠ Skipping {name}: {exc}")
            features[name] = None
    return features


# =============================================================================
# Quick test
# =============================================================================

def main():
    """Extract all features from one image given on the command line."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.features <image_path>")
        sys.exit(1)

    test_image = sys.argv[1]
    print(f"🔍 Extracting features from: {test_image}")
    results = extract_all_features(test_image)

    for name, img in results.items():
        if img is not None:
            print(f"  ✅ {name:6s} → shape: {img.shape}, dtype: {img.dtype}")
        else:
            print(f"  ❌ {name:6s} → failed")

    print("\n🎉 Feature extraction complete!")


if __name__ == "__main__":
    main()
