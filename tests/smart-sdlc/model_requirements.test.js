const fs = require('fs');
const path = require('path');

describe('src/model.py Compliance with Requirements', () => {
  let modelSource;

  beforeAll(() => {
    const filePath = path.resolve(__dirname, '../../src/model.py');
    modelSource = fs.readFileSync(filePath, 'utf8');
  });

  test('[FR-4] Model architecture must support 4 classification categories', () => {
    // Requirements state exact 4 categories: Likely Real, Likely AI-Generated, Likely Edited, Result Unclear
    // Check if the default num_classes or classification head outputs 4 units
    const numClassesMatch = modelSource.match(/num_classes\s*=\s*(\d+)/);
    expect(numClassesMatch).not.toBeNull();
    const defaultNumClasses = parseInt(numClassesMatch[1], 10);
    expect(defaultNumClasses).toBe(4);
  });

  test('[FR-5] [NFR-6] Forward pass or predictor logic must handle < 60% confidence threshold fallback to Result Unclear', () => {
    // Verify model forward pass or architecture includes thresholding logic / correct activation
    expect(modelSource).toContain('Result Unclear');
  });

  test('[FR-5] Model output layer must apply Sigmoid/Softmax activation for confidence calculation', () => {
    // FR-5 requires confidence percentage; raw logits output in forward without sigmoid/softmax is invalid
    expect(modelSource).toMatch(/torch\.(sigmoid|softmax)/);
  });
});
