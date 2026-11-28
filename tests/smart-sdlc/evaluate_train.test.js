const fs = require('fs');
const path = require('path');

describe('Python Model Requirements & Code Review Audits', () => {
  const evaluatePath = path.resolve(__dirname, '../../src/evaluate.py');
  const trainPath = path.resolve(__dirname, '../../src/train.py');

  let evaluateContent;
  let trainContent;

  beforeAll(() => {
    evaluateContent = fs.readFileSync(evaluatePath, 'utf8');
    trainContent = fs.readFileSync(trainPath, 'utf8');
  });

  test('[FR-4] Model evaluation supports 4-category classification', () => {
    // Requirements state exact classification into four categories: 'Likely Real', 'Likely AI-Generated', 'Likely Edited', 'Result Unclear'
    // Code review issue src/evaluate.py:1 indicates binary classification (Real/Fake) is used instead.
    expect(evaluateContent).not.toMatch(/["']Real["']\s*,\s*["']Fake["']/);
    expect(evaluateContent).toMatch(/Likely Real/);
    expect(evaluateContent).toMatch(/Likely AI-Generated/);
    expect(evaluateContent).toMatch(/Likely Edited/);
    expect(evaluateContent).toMatch(/Result Unclear/);
  });

  test('[FR-5] [NFR-6] Confidence below 60% defaults to Result Unclear', () => {
    // FR-5 & NFR-6 specify that scores below 60% automatically trigger 'Result Unclear'
    expect(evaluateContent).toMatch(/0\.6/);
  });

  test('[NFR-3] Unsafe torch.load is avoided to prevent arbitrary code execution', () => {
    // Code review issue src/evaluate.py:404 flags unsafe torch.load without weights_only=True
    const torchLoadLines = evaluateContent.split('\n').filter(line => line.includes('torch.load'));
    torchLoadLines.forEach(line => {
      expect(line).toMatch(/weights_only\s*=\s*True/);
    });
  });

  test('[NFR-3] No hardcoded Windows absolute paths in evaluate.py or train.py', () => {
    // Code review flags hardcoded Windows paths (f:/CV_CP/..., F:/Dataset) breaking cross-platform compatibility
    expect(evaluateContent).not.toMatch(/f:[\\\/]/i);
    expect(trainContent).not.toMatch(/f:[\\\/]/i);
  });

  test('[NFR-3] Safe file open calls with explicit encoding in training script', () => {
    // Code review flags open calls in train.py lacking explicit encoding
    const openLines = trainContent.split('\n').filter(line => line.includes('open('));
    openLines.forEach(line => {
      expect(line).toMatch(/encoding\s*=/);
    });
  });
});