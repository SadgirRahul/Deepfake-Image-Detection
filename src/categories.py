"""
Result categories and thresholds shared by the model, the predictor, the
apps and the evaluation code.

Standard library only, so anything that just needs to know the categories
(validation, the decision layer, tests, the web apps) can import it without
loading PyTorch or OpenCV.
"""

# FR-4: the four categories, in 4-class head output order.
CATEGORIES = ("Likely Real", "Likely AI-Generated", "Likely Edited", "Result Unclear")
UNCLEAR_CATEGORY = CATEGORIES[3]

# FR-5 / NFR-6: below this confidence the result is always "Result Unclear".
CONFIDENCE_THRESHOLD = 0.60

# Supported classifier head sizes.
BINARY_HEAD = 1
MULTICLASS_HEAD = len(CATEGORIES)


class ModelLoadError(RuntimeError):
    """Raised when model weights are missing, corrupted or incompatible."""
