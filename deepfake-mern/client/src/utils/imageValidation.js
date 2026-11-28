import {
  ACCEPTED_EXTENSIONS,
  ACCEPTED_MIME_TYPES,
  CORRUPTED_IMAGE_MESSAGE,
  MAX_FILE_SIZE_BYTES,
  UNSUPPORTED_FORMAT_MESSAGE,
} from './constants';

function extensionOf(name = '') {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

function hasImageSignature(bytes) {
  const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  const isPng = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a].every((b, i) => bytes[i] === b);
  const ascii = (start, end) => String.fromCharCode(...bytes.slice(start, end));
  const isWebp = ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP';
  return isJpeg || isPng || isWebp;
}

async function decodes(file) {
  if (typeof createImageBitmap !== 'function') {
    return true;
  }
  try {
    const bitmap = await createImageBitmap(file);
    bitmap.close?.();
    return true;
  } catch {
    return false;
  }
}

/**
 * FR-1 / FR-9 / NFR-5: check type, size and content before uploading.
 * Resolves to an error message, or '' when the file is acceptable.
 * The server repeats these checks; this only gives instant feedback.
 */
export async function validateImageFile(file) {
  if (!file) {
    return UNSUPPORTED_FORMAT_MESSAGE;
  }
  const typeOk = ACCEPTED_MIME_TYPES.includes(file.type)
    && ACCEPTED_EXTENSIONS.includes(extensionOf(file.name));
  if (!typeOk || file.size > MAX_FILE_SIZE_BYTES) {
    return UNSUPPORTED_FORMAT_MESSAGE;
  }
  if (file.size === 0) {
    return CORRUPTED_IMAGE_MESSAGE;
  }

  const header = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  if (!hasImageSignature(header)) {
    return UNSUPPORTED_FORMAT_MESSAGE;
  }
  if (!(await decodes(file))) {
    return CORRUPTED_IMAGE_MESSAGE;
  }
  return '';
}
