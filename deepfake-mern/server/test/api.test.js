// API tests that need no model or Python: run with `npm test` (node --test).
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, test } from 'node:test';

const TEST_KEY = 'test-api-key-0123456789';
const tmp = mkdtempSync(path.join(os.tmpdir(), 'deepfake-api-test-'));

// Configuration is read when the modules load, so set it before importing the app.
process.env.API_KEY = TEST_KEY;
process.env.UPLOAD_DIR = path.join(tmp, 'uploads');
process.env.AUDIT_LOG_FILE = path.join(tmp, 'validation-failures.jsonl');
process.env.CONSENT_LOG_FILE = path.join(tmp, 'consent.jsonl');

let server;
let base;

before(async () => {
  const { mkdirSync } = await import('node:fs');
  mkdirSync(process.env.UPLOAD_DIR, { recursive: true });
  const { default: app } = await import('../app.js');
  server = app.listen(0);
  await new Promise((resolve) => server.once('listening', resolve));
  base = `http://127.0.0.1:${server.address().port}`;
});

after(() => {
  server?.close();
  rmSync(tmp, { recursive: true, force: true });
});

test('GET /health answers 200 so hosts can check the service', async () => {
  const res = await fetch(`${base}/health`);
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), { status: 'ok' });
});

test('API endpoints refuse requests without the API key', async () => {
  const res = await fetch(`${base}/api/model/version`);
  assert.equal(res.status, 401);
});

test('API endpoints refuse a wrong API key', async () => {
  const res = await fetch(`${base}/api/model/version`, { headers: { 'X-API-Key': 'wrong' } });
  assert.equal(res.status, 401);
});

test('FR-9: a non-image upload is rejected with the exact message', async () => {
  const form = new FormData();
  form.append('image', new Blob(['not an image'], { type: 'text/plain' }), 'notes.txt');
  const res = await fetch(`${base}/api/detection/analyze`, {
    method: 'POST',
    headers: { 'X-API-Key': TEST_KEY },
    body: form,
  });
  assert.equal(res.status, 400);
  const body = await res.json();
  assert.equal(body.message, 'Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.');
});

test('Unknown routes answer 404', async () => {
  const res = await fetch(`${base}/no-such-route`);
  assert.equal(res.status, 404);
});
