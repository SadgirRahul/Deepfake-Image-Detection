import { appendFile, mkdir, readFile } from 'fs/promises';
import path from 'path';

/**
 * Append-only JSON-lines log. Entries hold metadata only (codes, sizes,
 * types, timestamps), never image content or file names chosen by users.
 */
export async function appendJsonLine(filePath, entry) {
  try {
    await mkdir(path.dirname(filePath), { recursive: true });
    await appendFile(filePath, `${JSON.stringify({ timestamp: new Date().toISOString(), ...entry })}\n`, 'utf-8');
  } catch (err) {
    // Logging must never break the request; report and continue.
    console.error(`[audit] could not write ${path.basename(filePath)}: ${err.message}`);
  }
}

export async function readJsonLines(filePath, limit = 100) {
  let raw;
  try {
    raw = await readFile(filePath, 'utf-8');
  } catch (err) {
    if (err.code === 'ENOENT') {
      return [];
    }
    throw err;
  }

  return raw
    .split('\n')
    .filter(Boolean)
    .slice(-limit)
    .reverse()
    .map((line) => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}
