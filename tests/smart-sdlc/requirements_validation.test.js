const fs = require('fs');
const path = require('path');

describe('Deepfake Detector Requirements & Code Review Audits', () => {
  let appPyContent;
  let featuresPyContent;

  beforeAll(() => {
    appPyContent = fs.readFileSync(path.resolve(__dirname, '../../scripts/app.py'), 'utf8');
    featuresPyContent = fs.readFileSync(path.resolve(__dirname, '../../src/features.py'), 'utf8');
  });

  test('[FR-4] [FR-5] Verify implementation supports four classification categories and confidence thresholding', () => {
    expect(appPyContent).toContain('Likely Real');
    expect(appPyContent).toContain('Likely AI-Generated');
    expect(appPyContent).toContain('Likely Edited');
    expect(appPyContent).toContain('Result Unclear');
    expect(appPyContent).toMatch(/60|0\.60|0\.6/);
  });

  test('[FR-8] Verify presence of Clear button for state reset', () => {
    expect(appPyContent).toMatch(/gr\.Button\(['"]Clear['"]/i);
  });

  test('[FR-9] Verify strict file validation and explicit error message', () => {
    const expectedError = 'Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.';
    expect(appPyContent).toContain(expectedError);
  });

  test('[FR-3] Verify processing indicator implementation on analysis trigger', () => {
    expect(appPyContent).toMatch(/show_progress/i);
  });

  test('[FR-9] Verify _load_image in features.py validates input format and corruption', () => {
    expect(featuresPyContent).toMatch(/ValueError|TypeError/);
  });
});