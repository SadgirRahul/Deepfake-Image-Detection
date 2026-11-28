const fs = require('fs');
const path = require('path');

describe('Dataset Constants and Allowed Extensions', () => {
  const datasetPyPath = path.resolve(__dirname, '../../src/dataset.py');

  test('[FR-1] [FR-9] ALLOWED_EXTENSIONS includes WebP (.webp) format', () => {
    const fileContent = fs.readFileSync(datasetPyPath, 'utf8');
    // Requirement FR-1 and FR-9 mandate WebP format support.
    // The code should include '.webp' in ALLOWED_EXTENSIONS.
    const allowedExtMatch = fileContent.match(/ALLOWED_EXTENSIONS\s*=\s*\{([^}]+)\}/);
    expect(allowedExtMatch).not.toBeNull();
    const extensionsStr = allowedExtMatch[1].toLowerCase();
    expect(extensionsStr).toContain('.webp');
  });

  test('[FR-1] [FR-9] DeepfakeDataset does not use hardcoded OS paths by default', () => {
    const fileContent = fs.readFileSync(datasetPyPath, 'utf8');
    // Requirement NFR-4 & cross-platform support: path defaults should not be hardcoded Windows paths
    expect(fileContent).not.toContain("default='F:/Dataset'");
    expect(fileContent).not.toContain('root_dir="F:/Dataset"');
  });
});
