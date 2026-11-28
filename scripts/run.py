"""Deepfake Detection — Unified Entry Point
==========================================

A single CLI script to train, evaluate, predict, or launch the web app.

Usage::

    python scripts/run.py --mode train                          # Train the model
    python scripts/run.py --mode train --epochs 30 --no_ela     # Train without ELA
    python scripts/run.py --mode evaluate                       # Evaluate on test set
    python scripts/run.py --mode predict --image photo.jpg      # Single prediction
    python scripts/run.py --mode app                            # Launch Gradio web app
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.paths import DEFAULT_DATA_DIR, DEFAULT_MODEL_PATH, DEFAULT_MODELS_DIR  # noqa: E402


def print_banner():
    print()
    print("=" * 58)
    print("  🔍  DEEPFAKE IMAGE DETECTION SYSTEM")
    print("  📚  Computer Vision Course Project")
    print("  🧠  Model: EfficientNet-B0 + ELA (6-channel)")
    print("=" * 58)
    print()


def _validated_bind(host, port):
    """Only a hostname of "localhost" or a literal IP address, and a TCP port, reach the app command."""
    import ipaddress

    if not 1 <= int(port) <= 65535:
        sys.exit(f"❌ Invalid port: {port}")
    if host == "localhost":
        return "localhost", int(port)
    try:
        return str(ipaddress.ip_address(host)), int(port)
    except ValueError:
        sys.exit(f"❌ Invalid host: {host!r}. Use localhost or an IP address such as 127.0.0.1 or 0.0.0.0.")


def main():
    parser = argparse.ArgumentParser(
        description="Deepfake Image Detection — End-to-End System",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["train", "evaluate", "predict", "app"],
        help=(
            "Operation mode:\n"
            "  train    — Train the model on the dataset\n"
            "  evaluate — Evaluate on the test set + generate plots\n"
            "  predict  — Predict a single image (requires --image)\n"
            "  app      — Launch the Gradio web interface"
        ),
    )
    parser.add_argument("--image", default=None, help="Image path (for predict mode)")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Dataset root directory (env: DATASET_DIR)")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH, help="Model weights path (env: MODEL_PATH)")
    parser.add_argument("--save_dir", default=DEFAULT_MODELS_DIR, help="Model save directory (env: MODELS_DIR)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--image_size", type=int, default=224, help="Input image size")
    parser.add_argument("--epochs", type=int, default=25, help="Total training epochs")
    parser.add_argument("--phase1_epochs", type=int, default=8, help="Phase 1 (head-only) epochs")
    parser.add_argument("--lr_head", type=float, default=1e-3, help="Learning rate for classifier head")
    parser.add_argument("--lr_backbone", type=float, default=1e-5, help="Learning rate for backbone")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--no_ela", action="store_true", help="Disable ELA channels (use RGB only)")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: 'auto', 'cpu', or 'cuda'",
    )
    parser.add_argument("--port", type=int, default=7861, help="Port for the web app")
    parser.add_argument("--host", default="127.0.0.1", help="Interface for the web app (default: localhost only)")

    args = parser.parse_args()

    print_banner()

    if args.device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    use_ela = not args.no_ela

    if args.mode == "train":
        from src.train import train_model, plot_training_curves

        config = {
            "data_dir": args.data_dir,
            "save_dir": args.save_dir,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "total_epochs": args.epochs,
            "phase1_epochs": args.phase1_epochs,
            "lr_head": args.lr_head,
            "lr_backbone": args.lr_backbone,
            "weight_decay": 1e-4,
            "patience": args.patience,
            "use_ela": use_ela,
            "device": device,
            "num_workers": args.num_workers,
        }

        _, history = train_model(config)
        plot_training_curves(history)

    elif args.mode == "evaluate":
        from src.evaluate import run_evaluation
        from src.model import ModelLoadError

        try:
            run_evaluation(
                model_path=args.model_path,
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                use_ela=use_ela,
                num_workers=args.num_workers,
                device=device,
            )
        except (ModelLoadError, FileNotFoundError) as exc:
            print(f"❌ {exc}")
            sys.exit(1)

        print("\n🎉 All evaluation artifacts saved in the results directory.")

    elif args.mode == "predict":
        if args.image is None:
            print("❌ Error: --image is required for predict mode.")
            print("   Example: python scripts/run.py --mode predict --image photo.jpg")
            sys.exit(1)
        if not os.path.exists(args.image):
            print(f"❌ Error: image not found: {args.image}")
            sys.exit(1)

        from src.predict import DeepfakePredictor, ImageValidationError, ModelLoadError

        try:
            predictor = DeepfakePredictor(
                model_path=args.model_path,
                use_ela=use_ela,
                device=device,
            )
            result = predictor.predict(args.image)
        except ImageValidationError as exc:
            print(f"❌ {exc.user_message}")
            sys.exit(1)
        except ModelLoadError as exc:
            print(f"❌ {exc}")
            sys.exit(1)
        except RuntimeError as exc:
            print(f"❌ Prediction failed: {exc}")
            sys.exit(1)

        print("\n" + "=" * 40)
        print("🔍 PREDICTION RESULT")
        print("=" * 40)
        print(f"  Result     : {result['category']}")
        print(f"  Confidence : {result['confidence']}%")
        print(f"  P(Fake)    : {result['probability']}")
        print(f"  Time       : {result['inference_time_ms']} ms")
        print(f"\n  {result['plain_language_explanation']}")
        print("=" * 40)

    elif args.mode == "app":
        import shlex
        import subprocess

        host, port = _validated_bind(args.host, args.port)
        app_path = Path(__file__).with_name("app.py")
        print(f"🚀 Launching Gradio app on http://{host}:{port}")
        try:
            # No shell is used, and host/port are validated above; quoting is defence in depth.
            subprocess.run(
                [sys.executable, str(app_path), f"--server_port={shlex.quote(str(port))}", f"--host={shlex.quote(host)}"],
                cwd=str(ROOT),
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            print(f"❌ The web app exited with status {exc.returncode}.")
            sys.exit(exc.returncode)
        except KeyboardInterrupt:
            print("\n👋 Web app stopped.")


if __name__ == "__main__":
    main()
