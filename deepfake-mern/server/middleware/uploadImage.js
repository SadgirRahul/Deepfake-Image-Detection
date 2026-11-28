import crypto from 'crypto';
import { unlink } from 'fs/promises';
import multer from 'multer';
import path from 'path';

import { loadEnv } from '../config/env.js';
import {
  MAX_UPLOAD_BYTES,
  UploadValidationError,
  checkDeclaredType,
  checkFileContent,
  logValidationFailure,
} from '../services/imageValidation.js';

const env = loadEnv();

const storage = multer.diskStorage({
  destination: (_, __, cb) => {
    cb(null, env.UPLOAD_DIR);
  },
  filename: (_, file, cb) => {
    // Server-chosen name only; the user's file name is never used on disk.
    const extension = path.extname(file.originalname || '').toLowerCase();
    cb(null, `${crypto.randomUUID()}${extension}`);
  },
});

const multerUpload = multer({
  storage,
  limits: { fileSize: MAX_UPLOAD_BYTES, files: 1 },
  fileFilter(_, file, cb) {
    try {
      checkDeclaredType(file);
      cb(null, true);
    } catch (err) {
      file.rejected = true;
      cb(err);
    }
  },
}).single('image');

export async function removeUpload(file) {
  if (!file?.path) {
    return;
  }
  try {
    await unlink(file.path);
  } catch {
    // Already gone.
  }
}

/**
 * Receives a single image under the field "image" and validates it
 * (FR-1, FR-9, NFR-5): JPEG/PNG/WebP, at most 10 MB, real image content.
 * Rejected uploads are deleted immediately and logged without content.
 */
export function uploadImage(req, res, next) {
  multerUpload(req, res, async (err) => {
    let validationError = err;

    if (err?.code === 'LIMIT_FILE_SIZE') {
      validationError = new UploadValidationError('FILE_TOO_LARGE');
    } else if (err instanceof multer.MulterError) {
      validationError = new UploadValidationError('INVALID_UPLOAD');
    }

    if (!validationError && !req.file) {
      validationError = new UploadValidationError('MISSING_FILE', 'Please choose an image to check.');
    }

    if (!validationError) {
      try {
        await checkFileContent(req.file);
      } catch (contentErr) {
        validationError = contentErr;
      }
    }

    if (validationError) {
      await removeUpload(req.file);
      if (validationError.isValidationError) {
        await logValidationFailure(req, validationError.code);
      }
      next(validationError);
      return;
    }

    next();
  });
}
