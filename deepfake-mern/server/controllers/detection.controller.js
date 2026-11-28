import { unlink } from 'fs/promises';
import path from 'path';

import { loadEnv } from '../config/env.js';
import { removeUpload } from '../middleware/uploadImage.js';
import { logValidationFailure } from '../services/imageValidation.js';
import { inferenceWorker } from '../services/inferenceWorker.js';

const env = loadEnv();

const IMAGE_ID_PATTERN = /^[0-9a-f-]{36}$/i;
const UPLOAD_ROOT = path.resolve(env.UPLOAD_DIR);

/** Path of a temporary upload, guaranteed to stay inside the upload folder. */
function uploadPathFor(fileName) {
  const target = path.resolve(UPLOAD_ROOT, path.basename(fileName));
  if (path.dirname(target) !== UPLOAD_ROOT) {
    throw Object.assign(new Error('Invalid upload path'), { statusCode: 400 });
  }
  return target;
}

/**
 * POST /api/detection/analyze (alias: POST /api/analyze)
 * FR-3 … FR-6, NFR-1, NFR-6. The uploaded file is deleted as soon as the
 * analysis finishes, whatever the outcome (NFR-3, NFR-7).
 */
export async function analyzeImage(req, res, next) {
  try {
    const result = await inferenceWorker.analyze(req.file.path);
    res.status(200).json({
      imageId: path.parse(req.file.filename).name,
      ...result,
    });
  } catch (err) {
    if (err.statusCode === 400) {
      // Rejected by the deeper Python check (e.g. a corrupted image).
      await logValidationFailure(req, err.code);
    }
    next(err);
  } finally {
    await removeUpload(req.file);
  }
}

/**
 * DELETE /api/images/:id (FR-8)
 * Removes any temporary data left for an image. Uploads are already deleted
 * after analysis, so this normally finds nothing; it always answers 204.
 */
export async function deleteImage(req, res, next) {
  const { id } = req.params;
  if (!IMAGE_ID_PATTERN.test(id)) {
    res.status(400).json({ code: 'INVALID_ID', message: 'Invalid image id.' });
    return;
  }

  try {
    await Promise.all(['.jpg', '.jpeg', '.png', '.webp'].map(async (ext) => {
      try {
        await unlink(uploadPathFor(`${id}${ext}`));
      } catch (err) {
        if (err.code !== 'ENOENT') {
          throw err;
        }
      }
    }));
    res.status(204).end();
  } catch (err) {
    next(err);
  }
}
