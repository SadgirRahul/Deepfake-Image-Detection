import {
  ANALYSIS_TIMEOUT_MS,
  API_BASE_URL,
  API_KEY,
  CATEGORIES,
  CONFIDENCE_THRESHOLD,
  UNCLEAR,
} from '../utils/constants';

const apiUrl = (path) => `${API_BASE_URL}/api${path}`;
const authHeaders = (extra = {}) => (API_KEY ? { 'X-API-Key': API_KEY, ...extra } : extra);

const GENERIC_ERROR = 'Something went wrong while checking this image. Please try again.';

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function toPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return 0;
  }
  return Math.min(100, Math.max(0, Math.round(numeric * 10) / 10));
}

function toImageSrc(base64) {
  if (!base64) {
    return '';
  }
  return base64.startsWith('data:') ? base64 : `data:image/png;base64,${base64}`;
}

/**
 * FR-4 / FR-5: exactly one of the four categories, and never a definite
 * answer below 60 % confidence (the server applies the same rule).
 */
export function resolveCategory(category, confidence) {
  if (!CATEGORIES.includes(category) || confidence < CONFIDENCE_THRESHOLD) {
    return UNCLEAR;
  }
  return category;
}

function normalizeResult(payload) {
  const confidence = toPercent(payload?.confidence);
  const visualizations = payload?.visualizations || {};
  return {
    imageId: payload?.imageId || null,
    category: resolveCategory(payload?.category, confidence),
    confidence,
    fakePct: toPercent(payload?.fake_pct),
    realPct: toPercent(payload?.real_pct),
    explanation: payload?.plain_language_explanation || '',
    suspiciousRegion: payload?.suspicious_region || '',
    inferenceTimeMs: Number(payload?.inference_time_ms) || 0,
    visualizations: {
      heatmap: toImageSrc(visualizations.heatmap),
      ela: toImageSrc(visualizations.ela),
      fft: toImageSrc(visualizations.fft),
      edges: toImageSrc(visualizations.edges),
      gradcam: toImageSrc(visualizations.gradcam),
    },
  };
}

/** POST /api/detection/analyze. Throws an Error with a user-facing message. */
export async function analyzeImage(file, { signal } = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(new DOMException('timeout', 'TimeoutError')), ANALYSIS_TIMEOUT_MS);
  const abortFromCaller = () => controller.abort(signal.reason);
  signal?.addEventListener('abort', abortFromCaller);

  try {
    const formData = new FormData();
    formData.append('image', file);

    const response = await fetch(apiUrl('/detection/analyze'), {
      method: 'POST',
      headers: authHeaders(),
      body: formData,
      signal: controller.signal,
    });
    const payload = await readJson(response);

    if (!response.ok) {
      // 4xx messages are written for users; hide anything else.
      const message = response.status < 500 && payload?.message ? payload.message : GENERIC_ERROR;
      throw new Error(message);
    }
    return normalizeResult(payload);
  } catch (err) {
    if (err?.name === 'AbortError' || err?.name === 'TimeoutError') {
      if (signal?.aborted) {
        throw err;
      }
      throw new Error('The analysis took too long. Please check your connection and try again.');
    }
    if (err instanceof TypeError) {
      throw new Error('Could not reach the detection service. Please check your connection.');
    }
    throw err;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener('abort', abortFromCaller);
  }
}

/** DELETE /api/images/:id: best effort; uploads are already removed after analysis. */
export function deleteImage(imageId) {
  if (!imageId) {
    return Promise.resolve();
  }
  return fetch(apiUrl(`/images/${encodeURIComponent(imageId)}`), { method: 'DELETE', headers: authHeaders() }).catch(() => {});
}

export async function fetchModelMetrics() {
  const response = await fetch(apiUrl('/model-metrics'), { headers: authHeaders() });
  if (!response.ok) {
    throw new Error('Model metrics unavailable');
  }
  return response.json();
}

/** POST /api/consent (NFR-7) */
export async function recordConsent(consent) {
  await fetch(apiUrl('/consent'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ consent }),
  });
}
