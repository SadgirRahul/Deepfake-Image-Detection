const fs = require('fs');
const path = require('path');

describe('Security, Binding, and Performance Audits', () => {
  let appPyContent;
  let featuresPyContent;

  beforeAll(() => {
    appPyContent = fs.readFileSync(path.resolve(__dirname, '../../scripts/app.py'), 'utf8');
    featuresPyContent = fs.readFileSync(path.resolve(__dirname, '../../src/features.py'), 'utf8');
  });

  test('[NFR-3] [NFR-7] Verify server does not expose open 0.0.0.0 binding without auth or hardcoded local paths', () => {
    expect(appPyContent).not.toMatch(/f:\/CV_CP\/models/i);
    expect(appPyContent).not.toContain('server_name="0.0.0.0"');
  });

  test('[NFR-5] Verify error handling and feature extraction failure safety', () => {
    expect(featuresPyContent).toMatch(/quality < 1|quality > 100|1 <= quality <= 100/);
    expect(featuresPyContent).not.toContain('except Exception as e:');
  });

  test('[NFR-5] Verify manual LBP performance does not use triple-nested Python loops', () => {
    const tripleLoopPattern = /for i in range[\s\S]*?for j in range[\s\S]*?for k in range/;
    expect(featuresPyContent).not.toMatch(tripleLoopPattern);
  });
});