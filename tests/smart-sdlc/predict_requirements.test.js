const fs = require('fs');
const path = require('path');

describe('src/predict.py Compliance with Requirements', () => {
  let predictSource;

  beforeAll(() => {
    const filePath = path.resolve(__dirname, '../../src/predict.py');
    predictSource = fs.readFileSync(filePath, 'utf8');
  });

  test('[FR-9] [NFR-5] Predictor must validate file size, format, and corruption before processing', () => {
    // Code review noted missing file size, format, and corruption validation
    expect(predictSource).toContain('Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.');
  });

  test('[FR-4] Predictor output categories must match the 4 required labels', () => {
    // FR-4 specifies 'Likely Real', 'Likely AI-Generated', 'Likely Edited', 'Result Unclear'
    // Implementation currently returns binary 'FAKE' / 'REAL'
    expect(predictSource).toContain('Likely Real');
    expect(predictSource).toContain('Likely AI-Generated');
  });

  test('[FR-6] Predictor must provide heatmap overlay with plain-language explanation', () => {
    // Implementation currently generates raw feature maps without plain-language explanation
    expect(predictSource).toContain('plain_language_explanation');
  });

  test('Model weight path must not be hardcoded to local Windows user directories', () => {
    expect(predictSource).not.toMatch(/f:\/CV_CP\/models/i);
  });
});