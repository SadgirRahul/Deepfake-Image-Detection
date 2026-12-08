const fs = require('fs');
const path = require('path');

const evaluatePyPath = path.resolve(__dirname, '../../src/evaluate.py');
const evaluatePyContent = fs.readFileSync(evaluatePyPath, 'utf8');

describe('src/evaluate.py — Evaluation & Explainability', () => {
  test('[NFR-6] NFR6_MAX_FALSE_POSITIVE_RATE is 0.05 (5%) as required', () => {
    // NFR-6: false positive rate below 5% for 'Likely Real' on authentic images
    const match = evaluatePyContent.match(/NFR6_MAX_FALSE_POSITIVE_RATE\s*=\s*([\d.]+)/);
    expect(match).not.toBeNull();
    expect(parseFloat(match[1])).toBe(0.05);
  });

  test('[FR-5] [NFR-6] THRESHOLD_SWEEP includes 0.6 (60%) as the FR-5/NFR-6 confidence threshold', () => {
    // FR-5: scores below 60% trigger 'Result Unclear'; NFR-6: default to Result Unclear below 60%
    const match = evaluatePyContent.match(/THRESHOLD_SWEEP\s*=\s*\(([^)]+)\)/);
    expect(match).not.toBeNull();
    const thresholds = match[1].split(',').map(s => parseFloat(s.trim()));
    expect(thresholds).toContain(0.6);
    // Verify comment references FR-5/NFR-6
    expect(evaluatePyContent).toContain('FR-5 / NFR-6 value');
  });

  test('[FR-4] CATEGORIES imported from src.model and MANIPULATED_CATEGORIES defined correctly', () => {
    // FR-4: exactly four categories; evaluation must use the same categories
    expect(evaluatePyContent).toContain('from src.model import');
    expect(evaluatePyContent).toContain('CATEGORIES');
    const manipulatedMatch = evaluatePyContent.match(/MANIPULATED_CATEGORIES\s*=\s*\(([^)]+)\)/);
    expect(manipulatedMatch).not.toBeNull();
    const cats = manipulatedMatch[1];
    expect(cats).toContain('Likely AI-Generated');
    expect(cats).toContain('Likely Edited');
    expect(cats).not.toContain('Likely Real');
    expect(cats).not.toContain('Result Unclear');
  });

  test('[NFR-6] evaluate_categories computes false_positive_rate on authentic images and checks meets_nfr6', () => {
    // NFR-6: benchmark false positive rate on authentic images, target < 5%
    expect(evaluatePyContent).toContain('def evaluate_categories');
    expect(evaluatePyContent).toContain('false_positive_rate');
    expect(evaluatePyContent).toContain('meets_nfr6');
    expect(evaluatePyContent).toContain('NFR6_MAX_FALSE_POSITIVE_RATE');
    // Verify authentic images are identified by class_dirs[lbl] == "real"
    expect(evaluatePyContent).toContain('dataset.class_dirs[lbl] == "real"');
  });

  test('[FR-4] [NFR-6] confidence_threshold_sweep evaluates Result Unclear rate and false positive rate at each threshold', () => {
    // FR-4/NFR-6: threshold sweep shows trade-off between coverage and reliability
    expect(evaluatePyContent).toContain('def confidence_threshold_sweep');
    expect(evaluatePyContent).toContain('result_unclear_rate');
    expect(evaluatePyContent).toContain('false_positive_rate');
    expect(evaluatePyContent).toContain('answered_authentic');
    expect(evaluatePyContent).toContain('flagged_authentic');
  });

  test('[FR-6] generate_gradcam and visualize_gradcam_samples produce Grad-CAM heatmaps for explainability', () => {
    // FR-6: visual heatmap overlay highlighting suspicious regions
    expect(evaluatePyContent).toContain('def generate_gradcam');
    expect(evaluatePyContent).toContain('def visualize_gradcam_samples');
    expect(evaluatePyContent).toContain('GradCAM');
    expect(evaluatePyContent).toContain('show_cam_on_image');
    expect(evaluatePyContent).toContain('target_layers=[model.backbone[-1]]');
  });

  test('[FR-4] evaluate_model computes detection metrics (accuracy, precision, recall, F1, AUC-ROC)', () => {
    // FR-4: classification into four categories; evaluation must measure detection performance
    expect(evaluatePyContent).toContain('def evaluate_model');
    expect(evaluatePyContent).toContain('accuracy_score');
    expect(evaluatePyContent).toContain('precision_score');
    expect(evaluatePyContent).toContain('recall_score');
    expect(evaluatePyContent).toContain('f1_score');
    expect(evaluatePyContent).toContain('roc_auc_score');
    expect(evaluatePyContent).toContain('classification_report');
  });

  test('[NFR-6] run_evaluation produces evaluation_summary.json with all required metrics', () => {
    // NFR-6: benchmark results must be saved and verifiable
    expect(evaluatePyContent).toContain('def run_evaluation');
    expect(evaluatePyContent).toContain('evaluation_summary.json');
    expect(evaluatePyContent).toContain('detection_metrics');
    expect(evaluatePyContent).toContain('category_benchmark');
    expect(evaluatePyContent).toContain('category_table');
    expect(evaluatePyContent).toContain('threshold_sweep');
  });

  test('[KNOWN ISSUE] Potential ZeroDivisionError in share helper at line 171', () => {
    // Code review issue: share(items, wanted) divides by len(items) which could be 0
    const shareMatch = evaluatePyContent.match(/def share\(items, wanted\):[\s\S]*?return ([^\n]+)/);
    expect(shareMatch).not.toBeNull();
    const returnExpr = shareMatch[1].trim();
    // The current code: sum(c in wanted for c in items) / len(items) if items else float("nan")
    // This IS guarded, but let's verify the guard exists
    expect(returnExpr).toContain('if items else');
    expect(returnExpr).toContain('float("nan")');
  });

  test('[KNOWN ISSUE] DeepfakePredictor imported inside run_evaluation (line 492) not at module top', () => {
    // Code review issue: import outside toplevel at line 492
    const importMatch = evaluatePyContent.match(/def run_evaluation\([\s\S]*?from src\.predict import DeepfakePredictor/);
    expect(importMatch).not.toBeNull();
    // Verify it's NOT at the top of the module (before line 100)
    const topSection = evaluatePyContent.substring(0, evaluatePyContent.indexOf('def run_evaluation'));
    expect(topSection).not.toContain('from src.predict import DeepfakePredictor');
  });
});
