const { categorize_probabilities, CONFIDENCE_THRESHOLD, MULTICLASS_HEAD } = require('../../src/model.py');

describe('Model Classification and Confidence Logic', () => {
  test('[FR-4] [FR-5] categorize_probabilities assigns correct category when confidence is above threshold', () => {
    const probs = [0.1, 0.8, 0.05, 0.05];
    const [category, confidence] = categorize_probabilities(probs);
    expect(category).toBe('Likely AI-Generated');
    expect(confidence).toBe(0.8);
  });

  test('[FR-5] [NFR-6] categorize_probabilities triggers Result Unclear when top probability is below 60%', () => {
    const probs = [0.4, 0.3, 0.2, 0.1];
    const [category, confidence] = categorize_probabilities(probs);
    expect(category).toBe('Result Unclear');
    expect(confidence).toBe(0.4);
  });

  test('[FR-4] categorize_probabilities throws error on invalid number of probabilities', () => {
    const probs = [0.5, 0.5];
    expect(() => categorize_probabilities(probs)).toThrow();
  });
});
