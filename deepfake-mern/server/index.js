import { mkdirSync, readdirSync, readFileSync, rmSync } from 'fs';
import http from 'http';
import https from 'https';
import path from 'path';

import app from './app.js';
import { loadEnv } from './config/env.js';
import { inferenceWorker } from './services/inferenceWorker.js';

const env = loadEnv();

// NFR-3 / NFR-7: no image outlives its analysis. Remove anything left behind
// by a crash before accepting new uploads.
mkdirSync(env.UPLOAD_DIR, { recursive: true });
for (const name of readdirSync(env.UPLOAD_DIR)) {
  rmSync(path.join(env.UPLOAD_DIR, name), { force: true, recursive: true });
}

function createServer() {
  if (env.TLS_CERT_FILE && env.TLS_KEY_FILE) {
    // NFR-3: TLS 1.3 only, AES-256-GCM cipher suite.
    return https.createServer({
      cert: readFileSync(env.TLS_CERT_FILE),
      key: readFileSync(env.TLS_KEY_FILE),
      minVersion: 'TLSv1.3',
      ciphers: 'TLS_AES_256_GCM_SHA384',
    }, app);
  }
  if (env.NODE_ENV === 'production') {
    console.warn('⚠️  Serving plain HTTP. Terminate TLS 1.3 in front of this server (see deploy/nginx.conf).');
  }
  return http.createServer(app);
}

const server = createServer();
const scheme = server instanceof https.Server ? 'https' : 'http';

function probeHealth(port) {
  return new Promise((resolve) => {
    const req = http.request(
      { hostname: 'localhost', port, path: '/health', method: 'GET', timeout: 800 },
      (res) => {
        let data = '';
        res.on('data', (chunk) => {
          data += chunk.toString();
        });
        res.on('end', () => {
          try {
            resolve(res.statusCode === 200 && JSON.parse(data)?.status === 'ok');
          } catch {
            resolve(false);
          }
        });
      },
    );
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
    req.on('error', () => resolve(false));
    req.end();
  });
}

server.on('error', async (err) => {
  if (err?.code === 'EADDRINUSE') {
    if (await probeHealth(env.PORT)) {
      console.log(`\nℹ️  Port ${env.PORT} is already in use (server already running).`);
      console.log('   Reuse the existing backend terminal, or stop it before starting a new one.\n');
      process.exitCode = 0;
    } else {
      console.error(`\n❌ Port ${env.PORT} is already in use by another process.`);
      console.error('   Close the process using it, or set a different PORT.\n');
      process.exitCode = 1;
    }
    inferenceWorker.stop();
    server.unref();
    return;
  }

  console.error(err);
  process.exitCode = 1;
  server.unref();
});

server.listen(env.PORT, () => {
  console.log(`Server running on ${scheme}://localhost:${env.PORT}`);
  // Load the model now so the first analysis is fast (NFR-1).
  inferenceWorker.start().catch((err) => {
    console.error(`⚠️  ${err.message} It will be retried on the next request.`);
  });
});

function shutdown() {
  inferenceWorker.stop();
  server.close(() => process.exit(0));
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
