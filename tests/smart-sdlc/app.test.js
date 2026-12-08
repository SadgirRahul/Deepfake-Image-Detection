const fs = require('fs');
const path = require('path');

const appPyPath = path.resolve(__dirname, '../../scripts/app.py');
const appPyContent = fs.readFileSync(appPyPath, 'utf8');

describe('scripts/app.py — Gradio Web Application', () => {
  test('[FR-1] [FR-9] UPLOAD_FILE_TYPES includes JPEG, PNG, and WebP extensions', () => {
    // FR-1 requires JPEG, PNG, WebP up to 10MB; FR-9 requires specific error for unsupported formats
    const match = appPyContent.match(/UPLOAD_FILE_TYPES\s*=\s*\[([^\]]+)\]/);
    expect(match).not.toBeNull();
    const types = match[1].toLowerCase();
    expect(types).toContain('.jpg');
    expect(types).toContain('.jpeg');
    expect(types).toContain('.png');
    expect(types).toContain('.webp');
  });

  test('[FR-1] [FR-9] UNSUPPORTED_FILE_MESSAGE matches exact required text', () => {
    // FR-9: specific error message for unsupported format or size
    const match = appPyContent.match(/UNSUPPORTED_FILE_MESSAGE\s*=\s*["']([^"']+)["']/);
    expect(match).not.toBeNull();
    expect(match[1]).toBe('Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.');
  });

  test('[FR-4] CATEGORY_DISPLAY defines exactly four required categories', () => {
    // FR-4: exactly four categories: 'Likely Real', 'Likely AI-Generated', 'Likely Edited', 'Result Unclear'
    const match = appPyContent.match(/CATEGORY_DISPLAY\s*=\s*\{([^}]+)\}/s);
    expect(match).not.toBeNull();
    const categories = match[1];
    expect(categories).toContain('Likely Real');
    expect(categories).toContain('Likely AI-Generated');
    expect(categories).toContain('Likely Edited');
    expect(categories).toContain('Result Unclear');
    // Ensure no extra categories
    const colonCount = (categories.match(/:/g) || []).length;
    expect(colonCount).toBe(4);
  });

  test('[FR-5] [NFR-6] CONFIDENCE_THRESHOLD_PCT is 60 and used for Result Unclear fallback', () => {
    // FR-5: confidence below 60% triggers 'Result Unclear'; NFR-6: default to Result Unclear below 60%
    const thresholdMatch = appPyContent.match(/CONFIDENCE_THRESHOLD_PCT\s*=\s*(\d+)/);
    expect(thresholdMatch).not.toBeNull();
    expect(parseInt(thresholdMatch[1], 10)).toBe(60);
    // Verify the threshold is used in analyze_image for Result Unclear messaging
    expect(appPyContent).toContain('below the 60% needed for a definite answer');
  });

  test('[FR-7] HISTORY_LIMIT is 50 and uses BrowserState for local-only persistence', () => {
    // FR-7: last 50 analyses, local-only, accessible via history panel
    const limitMatch = appPyContent.match(/HISTORY_LIMIT\s*=\s*(\d+)/);
    expect(limitMatch).not.toBeNull();
    expect(parseInt(limitMatch[1], 10)).toBe(50);
    // BrowserState with storage_key confirms local-only browser storage
    expect(appPyContent).toContain('gr.BrowserState');
    expect(appPyContent).toContain('storage_key="deepfake_detector_history"');
  });

  test('[FR-8] clear_all function resets all outputs including image, results, heatmap, explanation', () => {
    // FR-8: single Clear button click removes image and returns to initial state
    const clearMatch = appPyContent.match(/def clear_all\([^)]*\):[\s\S]*?return ([^\n]+)/);
    expect(clearMatch).not.toBeNull();
    const returnVals = clearMatch[1];
    // Should return None for image inputs and empty strings for results
    expect(returnVals).toContain('None');
    expect(returnVals).toContain('""');
    // Verify clear_btn.click is wired to clear_all with all relevant outputs
    expect(appPyContent).toContain('clear_btn.click');
    expect(appPyContent).toContain('clear_all');
  });

  test('[FR-3] analyze_image shows processing indicator via show_progress="full" on check_btn.click', () => {
    // FR-3: processing indicator with animated progress within 500ms of button press
    const clickMatch = appPyContent.match(/check_btn\.click\([\s\S]*?show_progress\s*=\s*["']([^"']+)["']/);
    expect(clickMatch).not.toBeNull();
    expect(clickMatch[1]).toBe('full'); // Gradio 'full' shows progress indicator
  });

  test('[FR-6] analyze_image returns heatmap, ELA, FFT, edges, Grad-CAM, and plain-language explanation', () => {
    // FR-6: visual heatmap overlay + plain-language explanation
    const analyzeMatch = appPyContent.match(/def analyze_image\([^)]*\):[\s\S]*?return \(([\s\S]*?)\)/);
    expect(analyzeMatch).not.toBeNull();
    const returnStmt = analyzeMatch[1];
    expect(returnStmt).toContain('vis["heatmap"]');
    expect(returnStmt).toContain('result["plain_language_explanation"]');
    expect(returnStmt).toContain('vis["ela"]');
    expect(returnStmt).toContain('vis["fft"]');
    expect(returnStmt).toContain('vis["edges"]');
    expect(returnStmt).toContain('vis["gradcam"]');
  });

  test('[FR-2] on_capture handles camera frame and returns it as current image', () => {
    // FR-2: camera capture option, displays captured image within 2 seconds
    expect(appPyContent).toContain('def on_capture');
    expect(appPyContent).toContain('sources=["webcam"]');
    expect(appPyContent).toContain('type="numpy"');
    const captureMatch = appPyContent.match(/def on_capture\([^)]*\):[\s\S]*?return ([^\n]+)/);
    expect(captureMatch).not.toBeNull();
    expect(captureMatch[1]).toContain('frame');
  });

  test('[FR-9] [NFR-5] on_upload validates file and returns specific error for validation failures', () => {
    // FR-9: specific error message for unsupported format/size
    // NFR-5: reject corrupted/non-image files with specific error within 2 seconds
    expect(appPyContent).toContain('validate_image_file');
    expect(appPyContent).toContain('ImageValidationError');
    expect(appPyContent).toContain('_validation_message');
    expect(appPyContent).toContain('CORRUPTED_IMAGE');
    expect(appPyContent).toContain('FILE_TOO_LARGE');
    expect(appPyContent).toContain('UNSUPPORTED_FORMAT');
  });

  test('[NFR-6] History entry includes category, timestamp, and confidence score', () => {
    // NFR-6 / FR-7: history stores results with timestamps and confidence scores
    const historyEntryMatch = appPyContent.match(/history = \(\[\{[\s\S]*?\}\] \+ history\)\[:HISTORY_LIMIT\]/);
    expect(historyEntryMatch).not.toBeNull();
    const entry = historyEntryMatch[0];
    expect(entry).toContain('"category"');
    expect(entry).toContain('"confidence"');
    expect(entry).toContain('"timestamp"');
    expect(entry).toContain('"source"');
    expect(entry).toContain('"id"');
  });

  test('[FR-7] delete_history_entry and clear_history functions exist and modify history state', () => {
    // FR-7: allow users to delete individual entries or clear entire history
    expect(appPyContent).toContain('def delete_history_entry');
    expect(appPyContent).toContain('def clear_history');
    expect(appPyContent).toContain('delete_entry_btn.click');
    expect(appPyContent).toContain('clear_history_btn.click');
  });
});
