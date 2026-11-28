import crypto from 'crypto';
import { createReadStream } from 'fs';
import { readFile, stat } from 'fs/promises';
import path from 'path';

import { loadEnv } from '../config/env.js';
import { appendJsonLine, readJsonLines } from '../utils/auditLog.js';

const env = loadEnv();

let cachedVersion = null;

function sha256File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    createReadStream(filePath)
      .on('data', (chunk) => hash.update(chunk))
      .on('end', () => resolve(hash.digest('hex')))
      .on('error', reject);
  });
}

/** GET /api/model/version (NFR-6): which weights are deployed. */
export async function getModelVersion(req, res, next) {
  try {
    const info = await stat(env.MODEL_PATH);
    if (!cachedVersion || cachedVersion.updatedAt !== info.mtime.toISOString()) {
      cachedVersion = {
        name: 'EfficientNet-B0 + ELA',
        file: path.basename(env.MODEL_PATH),
        sha256: await sha256File(env.MODEL_PATH),
        sizeBytes: info.size,
        updatedAt: info.mtime.toISOString(),
        categories: ['Likely Real', 'Likely AI-Generated', 'Likely Edited', 'Result Unclear'],
        confidenceThreshold: 60,
      };
    }
    res.status(200).json(cachedVersion);
  } catch (err) {
    if (err.code === 'ENOENT') {
      res.status(503).json({ code: 'MODEL_UNAVAILABLE', message: 'No model is deployed.' });
      return;
    }
    next(err);
  }
}

/** GET /api/model-metrics: published evaluation metrics for the UI. */
export async function getModelMetrics(req, res, next) {
  try {
    res.status(200).json(JSON.parse(await readFile(env.MODEL_METRICS_FILE, 'utf-8')));
  } catch (err) {
    next(err);
  }
}

/**
 * POST /api/consent (NFR-7)
 * Records whether the user allows their images to be used for model
 * training. The server never keeps images, so a "yes" has no effect today;
 * the record exists so that any future training pipeline can honour it.
 */
export async function recordConsent(req, res) {
  const { consent, sessionId } = req.body || {};
  if (typeof consent !== 'boolean') {
    res.status(400).json({ code: 'INVALID_CONSENT', message: 'consent must be true or false.' });
    return;
  }
  const safeSessionId = typeof sessionId === 'string' && /^[\w-]{8,64}$/.test(sessionId) ? sessionId : null;

  await appendJsonLine(env.CONSENT_LOG_FILE, {
    event: 'training_consent',
    consent,
    sessionId: safeSessionId,
  });
  res.status(201).json({ consent, recordedAt: new Date().toISOString() });
}

/** GET /api/validation-logs (admin, NFR-5). */
export async function getValidationLogs(req, res, next) {
  try {
    const limit = Math.min(500, Math.max(1, Number(req.query.limit) || 100));
    res.status(200).json({ entries: await readJsonLines(env.AUDIT_LOG_FILE, limit) });
  } catch (err) {
    next(err);
  }
}
