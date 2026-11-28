import { HISTORY_LIMIT } from './constants';

// FR-7: history lives only in this browser's localStorage, never on a server.
const STORAGE_KEY = 'deepfake-detector-history-v1';

export function loadHistory() {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || '[]');
    return Array.isArray(parsed) ? parsed.slice(0, HISTORY_LIMIT) : [];
  } catch {
    return [];
  }
}

export function saveHistory(entries) {
  const trimmed = entries.slice(0, HISTORY_LIMIT);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // Storage full: keep the results but drop the oldest thumbnails.
    try {
      const lighter = trimmed.map((entry, index) => (index < 10 ? entry : { ...entry, thumbnail: '' }));
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(lighter));
    } catch {
      // Storage unavailable (private mode); history stays in memory only.
    }
  }
  return trimmed;
}

/** Small JPEG data URL (max 96 px) so 50 entries fit in localStorage. */
export function createThumbnail(imageUrl, maxSize = 96) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxSize / Math.max(img.naturalWidth, img.naturalHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        resolve('');
        return;
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL('image/jpeg', 0.7));
    };
    img.onerror = () => resolve('');
    img.src = imageUrl;
  });
}
