"""
Deepfake Image Detector — Gradio Web Application
===================================================

Upload an image (JPEG, PNG or WebP, up to 10 MB) or take a photo with the
camera, press **Check Image**, and get one of four results — "Likely Real",
"Likely AI-Generated", "Likely Edited" or "Result Unclear" — with a
confidence score, a red heatmap of suspicious regions and a plain-language
explanation.  Recent results are kept in a history that is stored only in
your browser.

Usage::

    python scripts/app.py                      # http://127.0.0.1:7861
    python scripts/app.py --host 0.0.0.0       # LAN access, requires GRADIO_AUTH=user:password
    python scripts/app.py --ssl_certfile cert.pem --ssl_keyfile key.pem   # HTTPS

Environment variables:
    MODEL_PATH   Trained weights (default: <repo>/models/best_model.pth)
    GRADIO_AUTH  "user:password" required when binding to a non-local host
"""

from __future__ import annotations

import argparse
import inspect
import ipaddress
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from src.predict import (  # noqa: E402
    DeepfakePredictor,
    ImageValidationError,
    ModelLoadError,
    validate_image_file,
)

HISTORY_LIMIT = 50
CONFIDENCE_THRESHOLD_PCT = 60
UPLOAD_FILE_TYPES = [".jpg", ".jpeg", ".png", ".webp"]

# User-facing messages for rejected inputs (FR-9, NFR-5).
UNSUPPORTED_FILE_MESSAGE = "Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB."
VALIDATION_MESSAGES = {
    "UNSUPPORTED_FORMAT": UNSUPPORTED_FILE_MESSAGE,
    "FILE_TOO_LARGE": UNSUPPORTED_FILE_MESSAGE,
    "CORRUPTED_IMAGE": "This file could not be read as an image. It may be corrupted. Please try another file.",
    "FILE_NOT_FOUND": "The uploaded file is no longer available. Please upload it again.",
}

# How each category is presented (FR-4).
CATEGORY_DISPLAY = {
    "Likely Real": "✅ Likely Real",
    "Likely AI-Generated": "🤖 Likely AI-Generated",
    "Likely Edited": "✂️ Likely Edited",
    "Result Unclear": "❔ Result Unclear",
}


# =============================================================================
# Predictor (loaded once)
# =============================================================================

_predictor: DeepfakePredictor | None = None


def get_predictor() -> DeepfakePredictor:
    global _predictor
    if _predictor is None:
        _predictor = DeepfakePredictor(model_path=os.getenv("MODEL_PATH") or None, use_ela=True)
    return _predictor


def _validation_message(exc: ImageValidationError) -> str:
    return VALIDATION_MESSAGES.get(exc.code, UNSUPPORTED_FILE_MESSAGE)


def _alert(message: str) -> str:
    return f'<div role="alert" class="df-error">⚠️ {message}</div>' if message else ""


# =============================================================================
# Handlers
# =============================================================================

EMPTY_RESULTS = ("", None, "", None, None, None, None)


def on_upload(file_path):
    """Validate an uploaded file and show it (FR-1, FR-9)."""
    if not file_path:
        return None, None, "", "", *EMPTY_RESULTS
    try:
        validate_image_file(file_path)
    except ImageValidationError as exc:
        return None, None, "", _alert(_validation_message(exc)), *EMPTY_RESULTS
    return file_path, file_path, Path(file_path).name, "", *EMPTY_RESULTS


def on_capture(frame):
    """Use a camera snapshot as the current image (FR-2)."""
    if frame is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), *([gr.skip()] * len(EMPTY_RESULTS))
    return frame, frame, "Camera capture", "", *EMPTY_RESULTS


def analyze_image(current_image, source_name, history):
    """Run the analysis for the 'Check Image' button (FR-3 … FR-6)."""
    history = list(history or [])
    if current_image is None:
        return (_alert("Please upload an image or take a photo first."), *EMPTY_RESULTS,
                history, *_history_views(history))

    try:
        result = get_predictor().analyze(current_image)
    except ImageValidationError as exc:
        return (_alert(_validation_message(exc)), *EMPTY_RESULTS, history, *_history_views(history))
    except ModelLoadError as exc:
        return (_alert(f"The detection model is not available: {exc}"), *EMPTY_RESULTS,
                history, *_history_views(history))

    category = result["category"]
    confidence = result["confidence"]
    headline = f"## {CATEGORY_DISPLAY[category]}\n**Confidence: {confidence:.0f}%**"
    if category == "Result Unclear":
        headline += f" (below the {CONFIDENCE_THRESHOLD_PCT}% needed for a definite answer)"
    headline += f"  \n<small>Analysed in {result['inference_time_ms'] / 1000:.1f} s</small>"

    vis = result["visualizations"]
    history = ([{
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source_name or "Image",
        "category": category,
        "confidence": round(confidence, 1),
    }] + history)[:HISTORY_LIMIT]

    return ("", headline, vis["heatmap"], result["plain_language_explanation"],
            vis["ela"], vis["fft"], vis["edges"], vis["gradcam"],
            history, *_history_views(history))


def clear_all():
    """Remove the current image and all results (FR-8)."""
    return None, None, None, None, "", "", *EMPTY_RESULTS


# ---- History (FR-7, local to the browser) ----------------------------------

HISTORY_HEADERS = ["When", "Image", "Result", "Confidence"]


def _history_views(history):
    rows = [[h["timestamp"], h["source"], h["category"], f"{h['confidence']}%"] for h in history]
    choices = [(f"{h['timestamp']} · {h['source']} · {h['category']}", h["id"]) for h in history]
    return gr.update(value=rows or None), gr.update(choices=choices, value=None)


def load_history(history):
    return _history_views(list(history or []))


def delete_history_entry(entry_id, history):
    history = [h for h in (history or []) if h["id"] != entry_id]
    return history, *_history_views(history)


def clear_history(_history):
    return [], *_history_views([])


# =============================================================================
# UI
# =============================================================================

DESCRIPTION = """
# 🔍 DeepFake Image Detector

Check whether a picture is likely **real**, **made by AI**, or **edited**.
Upload a JPEG, PNG or WebP image (up to 10 MB) or take a photo, then press **Check Image**.
"""

CSS = """
.gradio-container { max-width: 1200px !important; }
.df-error { border: 2px solid #b91c1c; background: #fef2f2; color: #7f1d1d;
            padding: 0.75rem 1rem; border-radius: 0.5rem; font-weight: 600; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
"""

THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
_STYLE_IN_BLOCKS = "theme" in inspect.signature(gr.Blocks.__init__).parameters
_style_kwargs = {"theme": THEME, "css": CSS}

with gr.Blocks(title="DeepFake Image Detector", **(_style_kwargs if _STYLE_IN_BLOCKS else {})) as app:
    gr.Markdown(DESCRIPTION)

    current_image = gr.State(None)  # file path or camera frame
    source_name = gr.State("")
    history_state = gr.BrowserState([], storage_key="deepfake_detector_history")

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            with gr.Tab("Upload image"):
                upload_input = gr.File(
                    label="Choose an image (JPEG, PNG or WebP, max 10 MB)",
                    file_types=UPLOAD_FILE_TYPES,
                    file_count="single",
                    type="filepath",
                )
            with gr.Tab("Use camera"):
                camera_input = gr.Image(
                    label="Camera (allow camera access, then take a photo)",
                    sources=["webcam"],
                    type="numpy",
                )
            preview = gr.Image(label="Selected image", interactive=False, height=320)
            error_box = gr.HTML()
            with gr.Row():
                check_btn = gr.Button("Check Image", variant="primary", size="lg")
                clear_btn = gr.Button("Clear", variant="secondary", size="lg")

        with gr.Column(scale=1):
            result_md = gr.Markdown(label="Result")
            heatmap_output = gr.Image(
                label="Suspicious regions (stronger red = more suspicious)",
                interactive=False,
                height=320,
            )
            explanation_output = gr.Textbox(label="What this means", interactive=False, lines=5)

    with gr.Accordion("Technical details: forensic feature maps", open=False):
        with gr.Row(equal_height=True):
            ela_output = gr.Image(label="Error Level Analysis (ELA)", height=220)
            fft_output = gr.Image(label="FFT frequency spectrum", height=220)
            edge_output = gr.Image(label="Edge map", height=220)
            gradcam_output = gr.Image(label="Model attention (Grad-CAM)", height=220)

    with gr.Accordion("History (stored only in this browser, last 50)", open=False):
        history_table = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)
        with gr.Row():
            history_select = gr.Dropdown(label="Select an entry", choices=[])
            delete_entry_btn = gr.Button("Delete entry")
            clear_history_btn = gr.Button("Clear history", variant="stop")

    result_outputs = [result_md, heatmap_output, explanation_output,
                      ela_output, fft_output, edge_output, gradcam_output]
    history_views = [history_table, history_select]

    upload_input.upload(
        on_upload, inputs=[upload_input],
        outputs=[current_image, preview, source_name, error_box, *result_outputs],
        show_progress="minimal",
    )
    camera_input.change(
        on_capture, inputs=[camera_input],
        outputs=[current_image, preview, source_name, error_box, *result_outputs],
        show_progress="minimal",
    )
    check_btn.click(
        analyze_image, inputs=[current_image, source_name, history_state],
        outputs=[error_box, *result_outputs, history_state, *history_views],
        show_progress="full",
    )
    clear_btn.click(
        clear_all,
        outputs=[upload_input, camera_input, current_image, preview, source_name, error_box, *result_outputs],
        show_progress="hidden",
    )
    app.load(load_history, inputs=[history_state], outputs=history_views)
    delete_entry_btn.click(delete_history_entry, inputs=[history_select, history_state],
                           outputs=[history_state, *history_views])
    clear_history_btn.click(clear_history, inputs=[history_state],
                            outputs=[history_state, *history_views])


# =============================================================================
# Launch
# =============================================================================

def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _auth_from_env():
    raw = os.getenv("GRADIO_AUTH", "")
    if ":" not in raw:
        return None
    user, password = raw.split(":", 1)
    return (user, password) if user and password else None


def main():
    parser = argparse.ArgumentParser(description="DeepFake Image Detector web app")
    parser.add_argument("--server_port", type=int, default=7861)
    parser.add_argument("--host", default=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                        help="Interface to bind (default: localhost only)")
    parser.add_argument("--ssl_certfile", default=None, help="TLS certificate for HTTPS")
    parser.add_argument("--ssl_keyfile", default=None, help="TLS private key for HTTPS")
    args = parser.parse_args()

    auth = _auth_from_env()
    if not _is_loopback(args.host) and auth is None:
        raise SystemExit(
            f"Refusing to bind to {args.host} without authentication. "
            "Set GRADIO_AUTH=user:password or use the default localhost binding."
        )

    try:
        get_predictor()
    except ModelLoadError as exc:
        raise SystemExit(f"❌ {exc}") from exc

    scheme = "https" if args.ssl_certfile else "http"
    print(f"\n🚀 Starting Deepfake Detector Web App on {scheme}://{args.host}:{args.server_port}\n")
    app.launch(
        share=False,
        server_name=args.host,
        server_port=args.server_port,
        auth=auth,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        **({} if _STYLE_IN_BLOCKS else _style_kwargs),
    )


if __name__ == "__main__":
    main()
