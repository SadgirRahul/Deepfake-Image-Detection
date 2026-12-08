"""
Bridge between the Express server and the Python detector (src/predict.py).

Two modes:

* ``python predict.py <image_path>``: analyse one image and print one JSON
  object on stdout (exit 0), or a JSON error (exit 2 for a rejected image,
  1 for any other failure).
* ``python predict.py --serve``: keep the model loaded and answer requests
  forever.  Each stdin line is ``{"id": "...", "path": "..."}``; each stdout
  line is ``{"id": "...", "ok": true, "result": {...}}`` or
  ``{"id": "...", "ok": false, "status": 400|500, "error": {...}}``.  The
  first line printed is ``{"ready": true, ...}`` (or a fatal error).
  Loading torch and the model once keeps each analysis well under the
  10-second target (NFR-1).

stdout carries JSON only; library chatter is redirected to stderr.

Environment variables:
    CVCP_ROOT    Repository root containing ``src/`` (default: three levels up)
    MODEL_PATH   Trained weights (default: <repo>/models/best_model.pth)
    DEVICE       'cpu' or 'cuda' (default: auto)
    IMAGE_SIZE   Model input size (default: 224)
    USE_ELA      'true' / 'false' (default: true)
"""

import base64
import contextlib
import json
import logging
import os
import sys

import cv2
import numpy as np


def _repo_root():
    configured = os.getenv("CVCP_ROOT")
    if configured:
        return os.path.abspath(configured)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


ROOT = _repo_root()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Validation-failure logs (metadata only) go to stderr, which Express forwards.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(name)s %(message)s")

# stdout carries the JSON protocol only, so library start-up chatter goes to stderr.
with contextlib.redirect_stdout(sys.stderr):
    from src.predict import DeepfakePredictor, ImageValidationError, ModelLoadError  # noqa: E402

# Failures that can happen while loading the model or settings: missing or
# corrupt weights, a bad USE_ELA / IMAGE_SIZE value, unreadable files.
LOAD_ERRORS = (ModelLoadError, ValueError, OSError, RuntimeError)

# Failures that can happen while analysing one image (after validation):
# decoding or processing errors, file errors, running out of memory.  Anything
# else crashes the worker, which Express detects, answers with a 500 and restarts.
ANALYSIS_ERRORS = (RuntimeError, ValueError, OSError, MemoryError, cv2.error)


def _parse_bool(value, default=True):
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "y", "on"):
        return True
    if normalized in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"USE_ELA must be true or false, got {value!r}")


def _to_base64_png(rgb):
    """Encode an RGB / grayscale uint8 image as base64 PNG ('' if missing)."""
    if rgb is None:
        return ""
    image = np.asarray(rgb)
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", image)
    return base64.b64encode(buffer).decode("ascii") if ok else ""


def _serialize(result):
    vis = result.get("visualizations") or {}
    payload = {k: v for k, v in result.items() if k != "visualizations"}
    payload["visualizations"] = {name: _to_base64_png(img) for name, img in vis.items()}
    return payload


def _load_predictor():
    with contextlib.redirect_stdout(sys.stderr):
        return DeepfakePredictor(
            model_path=os.getenv("MODEL_PATH") or None,
            device=os.getenv("DEVICE") or None,
            use_ela=_parse_bool(os.getenv("USE_ELA")),
            image_size=int(os.getenv("IMAGE_SIZE") or "224"),
        )


def _analyze(predictor, image_path):
    """Return ``(status, body)``: 200 with the result, 400 / 500 with an error."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = predictor.analyze(image_path)
        return 200, _serialize(result)
    except ImageValidationError as exc:
        return 400, {"code": exc.code, "message": exc.user_message}
    except ANALYSIS_ERRORS as exc:
        print(f"analysis failed: {exc!r}", file=sys.stderr)
        return 500, {"code": "ANALYSIS_FAILED", "message": "The image could not be analysed. Please try again."}


def _emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def serve():
    try:
        predictor = _load_predictor()
    except LOAD_ERRORS as exc:
        _emit({"ready": False, "error": {"code": "MODEL_UNAVAILABLE", "message": str(exc)}})
        sys.exit(1)

    _emit({"ready": True, "model_path": os.path.basename(predictor.model_path),
           "num_classes": predictor.num_classes})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            request_id, image_path = request["id"], request["path"]
        except (ValueError, KeyError, TypeError):
            _emit({"id": None, "ok": False, "status": 400,
                   "error": {"code": "BAD_REQUEST", "message": "Malformed worker request."}})
            continue

        status, body = _analyze(predictor, image_path)
        if status == 200:
            _emit({"id": request_id, "ok": True, "result": body})
        else:
            _emit({"id": request_id, "ok": False, "status": status, "error": body})


def single(image_path):
    try:
        predictor = _load_predictor()
    except LOAD_ERRORS as exc:
        _emit({"error": {"code": "MODEL_UNAVAILABLE", "message": str(exc)}})
        sys.exit(1)

    status, body = _analyze(predictor, image_path)
    if status == 200:
        _emit(body)
        return
    _emit({"error": body})
    sys.exit(2 if status == 400 else 1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        serve()
    elif len(sys.argv) > 1:
        single(sys.argv[1])
    else:
        _emit({"error": {"code": "BAD_REQUEST", "message": "Usage: predict.py <image_path> | --serve"}})
        sys.exit(1)


if __name__ == "__main__":
    main()
