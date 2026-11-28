import { spawn } from 'child_process';
import crypto from 'crypto';
import readline from 'readline';

import { loadEnv, REPO_ROOT } from '../config/env.js';

const env = loadEnv();

const WORKER_ENV = {
  ...process.env,
  CVCP_ROOT: REPO_ROOT,
  MODEL_PATH: env.MODEL_PATH,
  PYTHONIOENCODING: 'utf-8',
  // Keep BLAS thread usage small to avoid memory allocation failures on constrained hosts.
  OPENBLAS_NUM_THREADS: '1',
  OMP_NUM_THREADS: '1',
  MKL_NUM_THREADS: '1',
  NUMEXPR_NUM_THREADS: '1',
  VECLIB_MAXIMUM_THREADS: '1',
};

function httpError(statusCode, code, message) {
  const err = new Error(message);
  err.statusCode = statusCode;
  err.code = code;
  // These messages are written for users and safe to return.
  err.expose = true;
  return err;
}

/**
 * One long-lived Python process that keeps the model loaded (NFR-1).
 * Requests are JSON lines matched to responses by id. The worker restarts
 * on the next request if it crashes.
 */
class InferenceWorker {
  constructor() {
    this.child = null;
    this.ready = null;
    this.pending = new Map();
  }

  start() {
    if (this.ready) {
      return this.ready;
    }

    this.ready = new Promise((resolve, reject) => {
      const child = spawn(env.PYTHON_EXECUTABLE, [env.PYTHON_SCRIPT, '--serve'], {
        stdio: ['pipe', 'pipe', 'pipe'],
        env: WORKER_ENV,
      });
      this.child = child;
      let started = false;

      readline.createInterface({ input: child.stdout }).on('line', (line) => {
        let message;
        try {
          message = JSON.parse(line);
        } catch {
          console.error('[inference] ignoring non-JSON worker output');
          return;
        }

        if (!started) {
          started = true;
          if (message.ready) {
            console.log(`[inference] worker ready (model: ${message.model_path}, outputs: ${message.num_classes})`);
            resolve();
          } else {
            reject(httpError(503, 'MODEL_UNAVAILABLE', 'The detection model is not available.'));
            console.error(`[inference] worker failed to start: ${message?.error?.message}`);
          }
          return;
        }

        const entry = this.pending.get(message.id);
        if (!entry) {
          return;
        }
        this.pending.delete(message.id);
        clearTimeout(entry.timer);
        if (message.ok) {
          entry.resolve(message.result);
        } else {
          entry.reject(httpError(message.status || 500, message.error?.code, message.error?.message));
        }
      });

      child.stderr.on('data', (chunk) => {
        process.stderr.write(`[inference] ${chunk}`);
      });

      child.on('error', (err) => {
        console.error(`[inference] could not start Python: ${err.message}`);
        this.reset(httpError(503, 'MODEL_UNAVAILABLE', 'The detection service is not available.'));
        if (!started) {
          reject(httpError(503, 'MODEL_UNAVAILABLE', 'The detection service is not available.'));
        }
      });

      child.on('exit', (code) => {
        console.error(`[inference] worker exited with code ${code}`);
        this.reset(httpError(500, 'ANALYSIS_FAILED', 'The image could not be analysed. Please try again.'));
        if (!started) {
          reject(httpError(503, 'MODEL_UNAVAILABLE', 'The detection model is not available.'));
        }
      });
    });

    // Allow a retry on the next request if start-up failed.
    this.ready.catch(() => {
      this.ready = null;
    });
    return this.ready;
  }

  reset(error) {
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(error);
    }
    this.pending.clear();
    this.child = null;
    this.ready = null;
  }

  async analyze(imagePath, timeoutMs = env.ANALYSIS_TIMEOUT_MS) {
    await this.start();
    const id = crypto.randomUUID();

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(httpError(504, 'ANALYSIS_TIMEOUT', 'The analysis took too long. Please try a smaller image.'));
        // A stuck worker would block every later request; restart it.
        this.child?.kill();
      }, timeoutMs);

      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ id, path: imagePath })}\n`);
    });
  }

  stop() {
    this.child?.kill();
    this.reset(httpError(503, 'MODEL_UNAVAILABLE', 'The detection service is shutting down.'));
  }
}

export const inferenceWorker = new InferenceWorker();
