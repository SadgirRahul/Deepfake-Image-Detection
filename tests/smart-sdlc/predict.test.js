const path = require('path');
const { classify_fake_probability, UNSUPPORTED_FORMAT_MESSAGE, ImageValidationError } = require('../../src/predict.py');

desclo = describe;

describe('Deepfake Prediction and Classification Rules', () => {
  test('[FR-4] [FR-5] [NFR-6] classify_fake_probability marks confidence below 60% as Result Unclear', () => {
    const [category, confidence] = classify_fake_probability(0.55, 0.1);
    expect(category).toBe('Result Unclear');
    expect(confidence).toBe(0.55);
  });

  test('[FR-4] [FR-5] [NFR-6] classify_fake_probability handles 60% boundary correctly for Likely Real', () => {
    const [category, confidence] = classify_fake_probability(0.40, 0.1);
    expect(category).toBe('Likely Real');
    expect(confidence).toBe(0.60);
  });

  test('[FR-4] classify_fake_probability detects Likely Edited when localization score is high', () => {
    const [category, confidence] = classify_fake_probability(0.80, 0.50);
    expect(category).toBe('Likely Edited');
    expect(confidence).toBe(0.80);
  });

  test('[FR-4] classify_fake_probability detects Likely AI-Generated when localization score is low', () => {
    const [category, confidence] = classify_fake_probability(0.80, 0.10);
    expect(category).toBe('Likely AI-Generated');
    expect(confidence).toBe(0.80);
  });

  test('[FR-9] UNSUPPORTED_FORMAT_MESSAGE matches the exact requirement text', () => {
    expect(UNSUPPORTED_FORMAT_MESSAGE).toBe(
      'Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.'
    );
  });
});
