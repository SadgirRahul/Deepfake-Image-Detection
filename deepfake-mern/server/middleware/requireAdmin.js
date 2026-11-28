import crypto from 'crypto';

import { loadEnv } from '../config/env.js';

const env = loadEnv();

function safeEqual(a, b) {
  const left = Buffer.from(a);
  const right = Buffer.from(b);
  return left.length === right.length && crypto.timingSafeEqual(left, right);
}

/** Admin endpoints need "Authorization: Bearer <ADMIN_TOKEN>"; disabled if unset. */
export function requireAdmin(req, res, next) {
  if (!env.ADMIN_TOKEN) {
    res.status(404).json({ code: 'NOT_FOUND', message: 'Route not found' });
    return;
  }
  const header = req.get('authorization') || '';
  const token = header.startsWith('Bearer ') ? header.slice(7) : '';
  if (!token || !safeEqual(token, env.ADMIN_TOKEN)) {
    res.status(401).json({ code: 'UNAUTHORIZED', message: 'Admin token required.' });
    return;
  }
  next();
}
