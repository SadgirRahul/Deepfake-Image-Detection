const { execSync } = require('child_process');
const path = require('path');

describe('Predict Bridge Python Script', () => {
  const scriptPath = path.resolve(__dirname, '../../deepfake-mern/server/model/predict.py');

  test('[FR-4] [FR-9] predict.py exits with status 1 when no arguments provided', () => {
    try {
      execSync(`python ${scriptPath}`, { stdio: 'pipe' });
      fail('Expected script to exit with non-zero status');
    } catch (error) {
      expect(error.status).toBe(1);
    }
  });
});
