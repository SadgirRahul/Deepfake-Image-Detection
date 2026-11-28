import { open } from 'fs/promises';
import path from 'path';

import { loadEnv } from '../config/env.js';
import { appendJsonLine } from '../utils/auditLog.js';

const env = loadEnv();

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
export const ALLOWED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);

// FR-9: the exact message shown for wrong type or size.
export const UNSUPPORTED_FORMAT_MESSAGE = 'Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.';
export const CORRUPTED_IMAGE_MESSAGE = 'This file could not be read as an image. It may be corrupted. Please upload JPEG, PNG, or WebP images under 10 MB.';

export class UploadValidationError extends Error {
  constructor(code, message = UNSUPPORTED_FORMAT_MESSAGE) {
    super(message);
    this.code = code;
    this.statusCode = 400;
    this.isValidationError = true;
  }
}

function detectFormat(header) {
  if (header.length >= 3 && header[0] === 0xff && header[1] === 0xd8 && header[2] === 0xff) {
    return 'image/jpeg';
  }
  if (header.length >= 8 && header.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
    return 'image/png';
  }
  if (header.length >= 12 && header.toString('ascii', 0, 4) === 'RIFF' && header.toString('ascii', 8, 12) === 'WEBP') {
    return 'image/webp';
  }
  return null;
}

/** Cheap checks on the declared type, run before the upload is written. */
export function checkDeclaredType(file) {
  const extension = path.extname(file.originalname || '').toLowerCase();
  if (!ALLOWED_MIME_TYPES.has(file.mimetype) || !ALLOWED_EXTENSIONS.has(extension)) {
    throw new UploadValidationError('UNSUPPORTED_FORMAT');
  }
}

/** Checks the stored file really is a JPEG/PNG/WebP by its magic bytes. */
export async function checkFileContent(file) {
  if (!file.size) {
    throw new UploadValidationError('CORRUPTED_IMAGE', CORRUPTED_IMAGE_MESSAGE);
  }
  const handle = await open(file.path, 'r');
  try {
    const { buffer, bytesRead } = await handle.read(Buffer.alloc(12), 0, 12, 0);
    if (!detectFormat(buffer.subarray(0, bytesRead))) {
      throw new UploadValidationError('UNSUPPORTED_FORMAT');
    }
  } finally {
    await handle.close();
  }
}

/** NFR-5: log a rejected upload without storing any of its content. */
export function logValidationFailure(req, code, file = req.file) {
  return appendJsonLine(env.AUDIT_LOG_FILE, {
    event: 'image_validation_failed',
    code,
    requestId: req.id,
    route: req.originalUrl,
    mimetype: file?.mimetype || null,
    extension: file?.originalname ? path.extname(file.originalname).toLowerCase() : null,
    sizeBytes: file?.size ?? (Number(req.headers['content-length']) || null),
  });
}
