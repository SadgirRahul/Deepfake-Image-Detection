const fs = require('fs');
const path = require('path');

describe('scripts/run.py CLI and Cross-Platform Handling', () => {
  const runPyPath = path.resolve(__dirname, '../../scripts/run.py');
  let fileContent;

  beforeAll(() => {
    fileContent = fs.readFileSync(runPyPath, 'utf8');
  });

  test('[NFR-4] CLI defaults avoid hardcoded Windows-specific absolute paths', () => {
    // Code review known issue: Hardcoded Windows-specific default paths break cross-platform support
    expect(fileContent).not.toContain('F:/Dataset');
    expect(fileContent).not.toContain('f:/CV_CP/models');
  });

  test('[FR-9] Predict mode validates input file existence before proceeding', () => {
    // Code review known issue: Predict mode validates argument presence but not file existence
    // It should check os.path.exists or Path.exists on args.image
    const predictSection = fileContent.substring(fileContent.indexOf('elif args.mode == "predict":'));
    expect(predictSection).toMatch(/os\.path\.exists|Path\([^)]+\)\.exists/);
  });

  test('[FR-4] Predict mode catches prediction errors gracefully without unhandled crashes', () => {
    // Code review known issue: Prediction errors are not caught, causing unhandled exceptions
    const predictSection = fileContent.substring(fileContent.indexOf('elif args.mode == "predict":'));
    expect(predictSection).toContain('try:');
    expect(predictSection).toContain('except');
  });

  test('[NFR-4] Subprocess launch of Gradio app verifies execution status', () => {
    // Code review known issue: Subprocess launch of Gradio app ignores failures (check=False)
    const appSection = fileContent.substring(fileContent.indexOf('elif args.mode == "app":'));
    expect(appSection).toContain('check=True');
  });
});
