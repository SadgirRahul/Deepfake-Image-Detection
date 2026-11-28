const { spawnSync } = require('child_process');
const path = require('path');

describe('Predictor and Validation Tests', () => {
  const predictPy = path.resolve(__dirname, '../../src/predict.py');

  test('[FR-9] [NFR-5] validate_image_file rejects unsupported extensions with exact message', () => {
    const pythonCode = `
import sys
from src.predict import validate_image_file, ImageValidationError
try:
    validate_image_file('test.txt')
except ImageValidationError as e:
    print(e.user_message)
    sys.exit(0)
`;
    const res = spawnSync('python', ['-c', pythonCode]);
    expect(res.stdout.toString()).toContain('Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.');
  });

  test('[FR-5] [NFR-6] classify_fake_probability forces Result Unclear below 60 percent confidence', () => {
    const pythonCode = `
from src.predict import classify_fake_probability
cat, conf = classify_fake_probability(0.55, 0.2)
print(f"{cat}|{conf}")
`;
    const res = spawnSync('python', ['-c', pythonCode]);
    expect(res.stdout.toString()).toContain('Result Unclear');
  });
});
