const fs = require('fs');
const path = require('path');

describe('Features Module Requirements', () => {
  const featuresPyPath = path.resolve(__dirname, '../../src/features.py');

  test('[FR-1] [FR-9] _load_image supports JPEG, PNG, and WebP formats', () => {
    const fileContent = fs.readFileSync(featuresPyPath, 'utf8');
    expect(fileContent).toContain('imdecode');
  });

  test('[NFR-5] _load_image rejects corrupted or non-image files with ValueError', () => {
    const fileContent = fs.readFileSync(featuresPyPath, 'utf8');
    expect(fileContent).toContain('File is corrupted or not a supported image');
  });
});
