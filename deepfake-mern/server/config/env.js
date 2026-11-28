import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

export const SERVER_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const REPO_ROOT = path.resolve(process.env.CVCP_ROOT || path.resolve(SERVER_ROOT, '..', '..'));

dotenv.config({ path: path.resolve(SERVER_ROOT, '.env') });

function resolvePythonExecutable() {
  if (process.env.PYTHON_EXECUTABLE) {
    return process.env.PYTHON_EXECUTABLE;
  }

  const venvCandidate = process.platform === 'win32'
    ? path.resolve(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
    : path.resolve(REPO_ROOT, '.venv', 'bin', 'python');

  if (fs.existsSync(venvCandidate)) {
    return venvCandidate;
  }

  return 'python';
}

function resolveFromServer(value, fallback) {
  return path.resolve(SERVER_ROOT, value || fallback);
}

export function loadEnv() {
  return {
    PORT: Number(process.env.PORT || 5000),
    NODE_ENV: process.env.NODE_ENV || 'development',
    CLIENT_URL: process.env.CLIENT_URL || 'http://localhost:5173',
    UPLOAD_DIR: resolveFromServer(process.env.UPLOAD_DIR, 'uploads'),
    PYTHON_EXECUTABLE: resolvePythonExecutable(),
    PYTHON_SCRIPT: resolveFromServer(process.env.PYTHON_SCRIPT, 'model/predict.py'),
    MODEL_PATH: path.resolve(process.env.MODEL_PATH || path.join(REPO_ROOT, 'models', 'best_model.pth')),
    MODEL_METRICS_FILE: resolveFromServer(process.env.MODEL_METRICS_FILE, 'data/model_metrics.json'),
    // NFR-1: give up on an analysis after this long.
    ANALYSIS_TIMEOUT_MS: Number(process.env.ANALYSIS_TIMEOUT_MS || 30000),
    // NFR-5: validation failures (metadata only) are appended here as JSON lines.
    AUDIT_LOG_FILE: resolveFromServer(process.env.AUDIT_LOG_FILE, 'logs/validation-failures.jsonl'),
    // NFR-7: consent decisions (no image data) are appended here.
    CONSENT_LOG_FILE: resolveFromServer(process.env.CONSENT_LOG_FILE, 'logs/consent.jsonl'),
    // Key the web app sends in "X-API-Key" for the API endpoints (open in development when unset).
    API_KEY: process.env.API_KEY || '',
    // Bearer token for admin-only endpoints; admin endpoints are disabled when unset.
    ADMIN_TOKEN: process.env.ADMIN_TOKEN || '',
    // NFR-3: serve HTTPS (TLS 1.3 only) when both files are configured.
    TLS_CERT_FILE: process.env.TLS_CERT_FILE || '',
    TLS_KEY_FILE: process.env.TLS_KEY_FILE || '',
  };
}
