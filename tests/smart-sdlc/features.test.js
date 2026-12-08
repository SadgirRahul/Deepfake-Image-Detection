const fs = require('fs');
const path = require('path');

describe('Features Module Image Loading and Validation', () => {
  const featuresPyPath = path.resolve(__dirname, '../../src/features.py');

  test('[FR-1] [FR-9] SUPPORTED_EXTENSIONS contains jpeg, jpg, png, and webp', () => {
    const content = fs.readFileSync(featuresPyPath, 'utf8');
    expect(content).toContain("'.jpg'");
    expect(content).toContain("'.jpeg'");
    expect(content).toContain("'.png'");
    expect(content).toContain("'.webp'");
  });

  test('[FR-9] [NFR-5] UNSUPPORTED_FORMAT_MESSAGE matches exact required wording', () => {
    const content = fs.readFileSync(featuresPyPath, 'utf8');
    expect(content).toContain('Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.');
  });

  test('[FR-1] MAX_FILE_SIZE_BYTES is correctly set to 10 MB', () => {
    const content = fs.readFileSync(featuresPyPath, 'utf8');
    expect(content).toContain('MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024');
  });
});
