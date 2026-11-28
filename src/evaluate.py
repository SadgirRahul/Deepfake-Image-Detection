"""
Evaluation & Explainability for Deepfake Detection
=====================================================

Evaluates the trained model on the test set and generates:
    - Detection metrics for authentic vs. manipulated (accuracy, precision,
      recall, F1, AUC-ROC), ROC and precision-recall curves
    - Four-category results (FR-4): how the full prediction pipeline labels
      each test image as "Likely Real", "Likely AI-Generated",
      "Likely Edited" or "Result Unclear"
    - NFR-6 benchmark: false-positive rate on authentic images (target
      < 5 %) and the share of answers falling back to "Result Unclear"
      below the 60 % confidence threshold, plus a threshold sweep
    - Grad-CAM attention heatmaps and a misclassified-sample gallery

All outputs go to ``<repo>/results`` (or ``RESULTS_DIR``).

Usage::

    python -m src.evaluate
    python -m src.evaluate --model_path models/best_model.pth --data_dir Dataset
"""

import os
import argparse
import json

import torch
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    classification_report,
)
from tqdm import tqdm

from src.dataset import get_dataloaders
from src.model import BINARY_HEAD, CATEGORIES, ModelLoadError, load_detector
from src.paths import DEFAULT_DATA_DIR, DEFAULT_MODEL_PATH, results_path

# Names for the two ground-truth groups used by the detection metrics.
DETECTION_GROUPS = ("Authentic", "Manipulated")

# NFR-6: at most 5 % of authentic images may be flagged as manipulated.
NFR6_MAX_FALSE_POSITIVE_RATE = 0.05

# Confidence thresholds reported in the sweep; 0.6 is the FR-5 / NFR-6 value.
THRESHOLD_SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9)

MANIPULATED_CATEGORIES = ("Likely AI-Generated", "Likely Edited")


# =============================================================================
# Scores
# =============================================================================

def _manipulation_scores(model, images):
    """P(manipulated) per image for either head type."""
    probs = model.predict_proba(images)
    if model.num_classes == BINARY_HEAD:
        return probs[:, 0]
    return probs[:, 1] + probs[:, 2]


def _is_manipulated(labels, class_dirs):
    """Ground truth as 0 (authentic) / 1 (manipulated) for any layout."""
    manipulated = {i for i, name in enumerate(class_dirs) if name in ("fake", "ai_generated", "edited")}
    return np.array([1 if int(lbl) in manipulated else 0 for lbl in labels])


def evaluate_model(model, test_loader, device, class_dirs=("real", "fake")):
    """
    Detection metrics: can the model tell authentic from manipulated images?

    Args:
        model: Trained DeepfakeDetector (binary or 4-class head).
        test_loader: Test DataLoader.
        device: ``"cpu"`` or ``"cuda"``.
        class_dirs: Class folder names of the dataset, in label order.

    Returns:
        dict: ``{"metrics": {...}, "y_true", "y_pred", "y_prob"}`` where
            ``y_true`` is 1 for manipulated images.
    """
    model.eval()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="🔍 Evaluating"):
            scores = _manipulation_scores(model, images.to(device))
            all_probs.extend(scores.cpu().numpy().flatten())
            all_labels.extend(labels.numpy().flatten())

    y_true = _is_manipulated(all_labels, class_dirs)
    y_prob = np.array(all_probs)
    y_pred = (y_prob > 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
    }

    print("\n" + "=" * 50)
    print("📊 TEST SET DETECTION RESULTS")
    print("=" * 50)
    for name, value in metrics.items():
        print(f"  {name:12s}: {value:.4f}")
    print("=" * 50)

    print("\n📋 Detection Report:")
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=list(DETECTION_GROUPS), zero_division=0))

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


# =============================================================================
# Four-category evaluation & NFR-6 benchmark
# =============================================================================

def evaluate_categories(predictor, dataset, limit=None):
    """
    Run the full prediction pipeline (validation + decision layer) on every
    test image and tabulate the FR-4 categories it assigns.

    Args:
        predictor: :class:`src.predict.DeepfakePredictor`.
        dataset: :class:`src.dataset.DeepfakeDataset` (uses its file paths).
        limit (int or None): Evaluate at most this many images.

    Returns:
        dict: ``{"table": (n_classes × 4) counts, "class_dirs",
            "confidences": [...], "categories": [...], "labels": [...],
            "benchmark": {...}}``
    """
    samples = dataset.samples[:limit] if limit else dataset.samples
    table = np.zeros((len(dataset.class_dirs), len(CATEGORIES)), dtype=int)
    categories, labels, confidences, prob_fakes = [], [], [], []

    for path, label in tqdm(samples, desc="🏷  Categorising"):
        result = predictor.predict(path)
        table[label, CATEGORIES.index(result["category"])] += 1
        categories.append(result["category"])
        labels.append(label)
        confidences.append(result["confidence"] / 100.0)
        prob_fakes.append(result["probability"])

    authentic = [c for c, lbl in zip(categories, labels) if dataset.class_dirs[lbl] == "real"]
    manipulated = [c for c, lbl in zip(categories, labels) if dataset.class_dirs[lbl] != "real"]

    def share(items, wanted):
        return sum(c in wanted for c in items) / len(items) if items else float("nan")

    benchmark = {
        "authentic_images": len(authentic),
        "manipulated_images": len(manipulated),
        # NFR-6: authentic images wrongly flagged as AI-generated or edited.
        "false_positive_rate": share(authentic, MANIPULATED_CATEGORIES),
        "authentic_labelled_likely_real": share(authentic, ("Likely Real",)),
        # Manipulated images that slipped through as "Likely Real".
        "missed_manipulation_rate": share(manipulated, ("Likely Real",)),
        "result_unclear_rate": share(categories, ("Result Unclear",)),
    }
    benchmark["meets_nfr6"] = benchmark["false_positive_rate"] < NFR6_MAX_FALSE_POSITIVE_RATE

    print("\n" + "=" * 50)
    print("🏷  FOUR-CATEGORY RESULTS (NFR-6 benchmark)")
    print("=" * 50)
    for name, value in benchmark.items():
        print(f"  {name:32s}: {value:.4f}" if isinstance(value, float) else f"  {name:32s}: {value}")
    if benchmark["authentic_images"] < 10000:
        print(f"  ℹ NFR-6 specifies 10,000 verified authentic images; "
              f"this run used {benchmark['authentic_images']:,}.")
    print("=" * 50)

    return {
        "table": table,
        "class_dirs": dataset.class_dirs,
        "categories": categories,
        "labels": labels,
        "confidences": confidences,
        "prob_fakes": prob_fakes,
        "benchmark": benchmark,
    }


def confidence_threshold_sweep(category_results, thresholds=THRESHOLD_SWEEP):
    """
    How the "Result Unclear" fallback trades coverage for reliability.

    For each threshold: the share of images that would be "Result Unclear",
    and the false-positive rate on authentic images among the rest.
    """
    rows = []
    class_dirs = category_results["class_dirs"]
    for threshold in thresholds:
        unclear = 0
        flagged_authentic = 0
        answered_authentic = 0
        for conf, prob_fake, label in zip(
            category_results["confidences"], category_results["prob_fakes"], category_results["labels"]
        ):
            if conf < threshold:
                unclear += 1
                continue
            if class_dirs[label] == "real":
                answered_authentic += 1
                flagged_authentic += prob_fake >= 0.5
        total = len(category_results["labels"]) or 1
        rows.append({
            "threshold": threshold,
            "result_unclear_rate": unclear / total,
            "false_positive_rate": flagged_authentic / answered_authentic if answered_authentic else float("nan"),
        })

    print("\n📐 Confidence threshold sweep (current setting: 0.6)")
    for row in rows:
        print(f"  ≥{row['threshold']:.1f}: unclear {row['result_unclear_rate']:.3f}  |  "
              f"false positives {row['false_positive_rate']:.3f}")
    return rows


def plot_category_matrix(category_results, save_path=None):
    """Heatmap of true class (rows) against assigned FR-4 category (columns)."""
    save_path = save_path or results_path("category_matrix.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    table = category_results["table"]
    fig, ax = plt.subplots(figsize=(10, 2 + 1.2 * len(table)))
    sns.heatmap(
        table,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(CATEGORIES),
        yticklabels=[f"true: {d}" for d in category_results["class_dirs"]],
        ax=ax,
        annot_kws={"size": 14},
    )
    ax.set_xlabel("Assigned category", fontsize=13)
    ax.set_ylabel("Ground truth", fontsize=13)
    ax.set_title("Four-Category Results", fontsize=15, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Category matrix saved to: {save_path}")


# =============================================================================
# Curves
# =============================================================================

def plot_roc_curve(y_true, y_prob, save_path=None):
    """Plot and save the ROC curve with AUC score."""
    save_path = save_path or results_path("roc_curve.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, "b-", linewidth=2, label=f"Model (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], "r--", linewidth=1, label="Random (AUC = 0.5000)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="blue")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve (authentic vs. manipulated)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ ROC curve saved to: {save_path}")


def plot_precision_recall_curve(y_true, y_prob, save_path=None):
    """Plot and save the precision-recall curve."""
    save_path = save_path or results_path("pr_curve.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, "g-", linewidth=2, label="Precision-Recall")
    ax.fill_between(recall, precision, alpha=0.1, color="green")
    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curve", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Precision-Recall curve saved to: {save_path}")


# =============================================================================
# Grad-CAM & misclassified samples
# =============================================================================

_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


def _denormalize(img_tensor):
    rgb = img_tensor[:3].permute(1, 2, 0).numpy()
    return (rgb * _STD + _MEAN).clip(0, 1).astype(np.float32)


def generate_gradcam(model, image_tensor, device):
    """
    Generate a Grad-CAM heatmap (H, W) in [0, 1] for a single image, using
    the last backbone block.  Returns None if pytorch-grad-cam is missing.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import (
            BinaryClassifierOutputTarget,
            ClassifierOutputTarget,
        )
    except ImportError:
        print("⚠ pytorch-grad-cam not installed. Skipping Grad-CAM.")
        return None

    input_tensor = image_tensor.unsqueeze(0).to(device)
    if model.num_classes == BINARY_HEAD:
        target = BinaryClassifierOutputTarget(1)
    else:
        with torch.no_grad():
            target = ClassifierOutputTarget(int(model(input_tensor).argmax(dim=1)))

    with GradCAM(model=model, target_layers=[model.backbone[-1]]) as cam:
        return cam(input_tensor=input_tensor, targets=[target])[0]


def _collect_samples(model, test_loader, device, class_dirs, limit):
    samples = []
    with torch.no_grad():
        for images, labels in test_loader:
            scores = _manipulation_scores(model, images.to(device)).cpu().numpy().flatten()
            truth = _is_manipulated(labels.numpy().flatten(), class_dirs)
            for i in range(images.size(0)):
                pred = int(scores[i] > 0.5)
                samples.append({
                    "tensor": images[i],
                    "truth": int(truth[i]),
                    "pred": pred,
                    "prob": float(scores[i]),
                    "correct": int(truth[i]) == pred,
                })
            if len(samples) >= limit:
                break
    return samples


def visualize_gradcam_samples(model, test_loader, device, n_samples=8, save_dir=None,
                              class_dirs=("real", "fake")):
    """Grad-CAM visualizations for correctly and incorrectly classified images."""
    try:
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        print("⚠ pytorch-grad-cam not installed. Skipping Grad-CAM visualization.")
        return

    save_dir = save_dir or results_path("grad_cam_samples")
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    samples = _collect_samples(model, test_loader, device, class_dirs, n_samples * 4)
    correct = [s for s in samples if s["correct"]]
    incorrect = [s for s in samples if not s["correct"]]
    selected = (incorrect[:n_samples // 2] + correct[:n_samples // 2])[:n_samples]

    if not selected:
        print("⚠ No samples found for Grad-CAM.")
        return

    fig, axes = plt.subplots(2, len(selected), figsize=(4 * len(selected), 8))
    if len(selected) == 1:
        axes = axes.reshape(2, 1)

    for i, sample in enumerate(selected):
        heatmap = generate_gradcam(model, sample["tensor"], device)
        rgb = _denormalize(sample["tensor"])
        true_name = DETECTION_GROUPS[sample["truth"]]
        pred_name = DETECTION_GROUPS[sample["pred"]]

        axes[0, i].imshow(rgb)
        axes[0, i].set_title(
            f"True: {true_name}\nPred: {pred_name} ({sample['prob']:.2f})",
            color="green" if sample["correct"] else "red", fontsize=10,
        )
        axes[0, i].axis("off")

        cam_image = show_cam_on_image(rgb, heatmap, use_rgb=True) if heatmap is not None else rgb
        axes[1, i].imshow(cam_image)
        axes[1, i].set_title("Grad-CAM", fontsize=10)
        axes[1, i].axis("off")

        if heatmap is not None:
            cv2.imwrite(
                os.path.join(save_dir, f"gradcam_{i}_{true_name}_{pred_name}.png"),
                cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR),
            )

    plt.suptitle("Grad-CAM Attention Maps", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "gradcam_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Grad-CAM samples saved to: {save_dir}")


def show_misclassified(model, test_loader, device, n=10, save_path=None, class_dirs=("real", "fake")):
    """Display and save a grid of misclassified test images."""
    save_path = save_path or results_path("misclassified.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()

    misclassified = []
    with torch.no_grad():
        for images, labels in test_loader:
            scores = _manipulation_scores(model, images.to(device)).cpu().numpy().flatten()
            truth = _is_manipulated(labels.numpy().flatten(), class_dirs)
            for i in range(images.size(0)):
                pred = int(scores[i] > 0.5)
                if truth[i] != pred:
                    misclassified.append({"tensor": images[i], "truth": int(truth[i]),
                                          "pred": pred, "prob": float(scores[i])})
                if len(misclassified) >= n:
                    break
            if len(misclassified) >= n:
                break

    if not misclassified:
        print("🎉 No misclassified samples found!")
        return

    cols = min(5, len(misclassified))
    rows = (len(misclassified) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)

    for i, sample in enumerate(misclassified):
        r, c = divmod(i, cols)
        axes[r, c].imshow(_denormalize(sample["tensor"]))
        axes[r, c].set_title(
            f"True: {DETECTION_GROUPS[sample['truth']]} | Pred: {DETECTION_GROUPS[sample['pred']]}\n"
            f"P(manipulated): {sample['prob']:.2f}",
            fontsize=9, color="red",
        )
        axes[r, c].axis("off")

    for i in range(len(misclassified), rows * cols):
        r, c = divmod(i, cols)
        axes[r, c].axis("off")

    plt.suptitle("Misclassified Images", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Misclassified samples saved to: {save_path}")


# =============================================================================
# Full run
# =============================================================================

def run_evaluation(model_path, data_dir, batch_size=32, use_ela=True, num_workers=2,
                   device=None, category_limit=None):
    """Load the model and dataset, then produce every evaluation artifact."""
    from src.predict import DeepfakePredictor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_detector(model_path, use_ela=use_ela, device=device)
    print(f"✅ Model loaded from: {model_path} ({model.num_classes} output(s))")

    loaders = get_dataloaders(root_dir=data_dir, batch_size=batch_size, use_ela=use_ela,
                              num_workers=num_workers)
    class_dirs = loaders["class_dirs"]
    test_loader = loaders["test"]

    results = evaluate_model(model, test_loader, device, class_dirs)
    plot_roc_curve(results["y_true"], results["y_prob"])
    plot_precision_recall_curve(results["y_true"], results["y_prob"])

    predictor = DeepfakePredictor(model_path=model_path, use_ela=use_ela, device=device)
    category_results = evaluate_categories(predictor, test_loader.dataset, limit=category_limit)
    plot_category_matrix(category_results)
    sweep = confidence_threshold_sweep(category_results)

    show_misclassified(model, test_loader, device, class_dirs=class_dirs)
    visualize_gradcam_samples(model, test_loader, device, class_dirs=class_dirs)

    summary_path = results_path("evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "detection_metrics": {k: float(v) for k, v in results["metrics"].items()},
            "category_benchmark": category_results["benchmark"],
            "category_table": {
                "rows": list(class_dirs),
                "columns": list(CATEGORIES),
                "counts": category_results["table"].tolist(),
            },
            "threshold_sweep": sweep,
        }, f, indent=2)
    print(f"✅ Summary saved to: {summary_path}")
    return results, category_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Deepfake Detector")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--no_ela", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--category_limit", type=int, default=None,
                        help="Only categorise the first N test images (faster)")
    args = parser.parse_args()

    print("=" * 50)
    print("📊 DEEPFAKE DETECTION — EVALUATION")
    print("=" * 50)

    try:
        run_evaluation(args.model_path, args.data_dir, args.batch_size, not args.no_ela,
                       args.num_workers, category_limit=args.category_limit)
    except (ModelLoadError, FileNotFoundError) as exc:
        raise SystemExit(f"❌ {exc}") from exc

    print("\n🎉 All evaluation artifacts generated in the results directory.")
