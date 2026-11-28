import crypto from 'crypto';

import { loadEnv } from '../config/env.js';

const env = loadEnv();
let warned = false;

function safeEqual(a, b) {
  const left = Buffer.from(a);
  const right = Buffer.from(b);
  return left.length === right.length && crypto.timingSafeEqual(left, right);
}

/**
 * API endpoints require the client's key in the "X-API-Key" header (design: these endpoints
 * need authentication). The key identifies the client application, not a person: it is built
 * into the web app, so it stops anonymous scripted use of the API, not a determined user.
 *
 * API_KEY unset: allowed in development (with a warning), refused in production (fail closed).
 */
export function authenticateApiKey(req, res, next) {
  if (!env.API_KEY) {
    if (env.NODE_ENV === 'production') {
      res.status(503).json({ code: 'AUTH_NOT_CONFIGURED', message: 'The service is not configured yet. Please try again later.' });
      return;
    }
    if (!warned) {
      console.warn('[auth] API_KEY is not set: API endpoints are open (development only).');
      warned = true;
    }
    next();
    return;
  }
  const key = req.get('x-api-key') || '';
  if (!key || !safeEqual(key, env.API_KEY)) {
    res.status(401).json({ code: 'UNAUTHORIZED', message: 'This request is not authorised.' });
    return;
  }
  next();
}
