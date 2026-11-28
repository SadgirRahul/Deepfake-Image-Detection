export const APP_NAME = import.meta.env.VITE_APP_NAME || 'DeepFake Image Detector';

// Empty means "same origin": the Vite dev server proxies /api to the backend,
// and in production nginx serves both behind one HTTPS origin.
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').toString().replace(/\/$/, '');
// Sent as "X-API-Key" on every API call; must match API_KEY on the server.
export const API_KEY = (import.meta.env.VITE_API_KEY || '').toString();

// NFR-1: stop waiting for an analysis after this long.
export const ANALYSIS_TIMEOUT_MS = Number(import.meta.env.VITE_ANALYSIS_TIMEOUT_MS || 30000);

// FR-1 / FR-9
export const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024;
export const ACCEPTED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
export const ACCEPTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];
export const UNSUPPORTED_FORMAT_MESSAGE = 'Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.';
export const CORRUPTED_IMAGE_MESSAGE = 'This file could not be read as an image. It may be corrupted. Please try another file.';

// FR-4 / FR-5 / NFR-6
export const CONFIDENCE_THRESHOLD = 60;
export const UNCLEAR = 'Result Unclear';

export const CATEGORY_META = {
  'Likely Real': {
    short: 'Real',
    tone: 'text-emerald-300 border-emerald-400/60 bg-emerald-500/10',
    bar: 'bg-emerald-400',
    icon: '✓',
    summary: 'No clear signs of AI generation or editing were found.',
  },
  'Likely AI-Generated': {
    short: 'AI-generated',
    tone: 'text-rose-300 border-rose-400/60 bg-rose-500/10',
    bar: 'bg-rose-400',
    icon: '⚠',
    summary: 'The image shows patterns typical of AI image generators.',
  },
  'Likely Edited': {
    short: 'Edited',
    tone: 'text-amber-300 border-amber-400/60 bg-amber-500/10',
    bar: 'bg-amber-400',
    icon: '✂',
    summary: 'Part of the image looks changed or pasted in.',
  },
  [UNCLEAR]: {
    short: 'Unclear',
    tone: 'text-slate-100 border-slate-400/60 bg-slate-500/10',
    bar: 'bg-slate-300',
    icon: '?',
    summary: 'The system could not reach a confident answer.',
  },
};

export const CATEGORIES = Object.keys(CATEGORY_META);

export const HISTORY_LIMIT = 50;
