import crypto from 'crypto';
import express from 'express';
import cors from 'cors';
import helmet from 'helmet';
import morgan from 'morgan';

import { loadEnv } from './config/env.js';
import detectionRoutes from './routes/detection.routes.js';
import { notFound } from './middleware/notFound.js';
import { errorHandler } from './middleware/errorHandler.js';

const app = express();
const env = loadEnv();

const corsOptions = {
  origin(origin, callback) {
    if (!origin || origin === env.CLIENT_URL) {
      callback(null, true);
      return;
    }

    if (env.NODE_ENV === 'development'
      && (origin.startsWith('http://localhost:') || origin.startsWith('http://127.0.0.1:'))) {
      callback(null, true);
      return;
    }

    callback(new Error('Not allowed by CORS'));
  },
};

app.disable('x-powered-by');
app.use((req, res, next) => {
  req.id = crypto.randomUUID();
  res.setHeader('X-Request-Id', req.id);
  next();
});
app.use(cors(corsOptions));
app.use(helmet({
  // NFR-3: browsers must keep using HTTPS once they have seen it.
  strictTransportSecurity: { maxAge: 31536000, includeSubDomains: true },
}));
// Log method, path, status and timing only (no bodies, no query strings with data).
app.use(morgan(env.NODE_ENV === 'production' ? 'tiny' : 'dev'));
app.use(express.json({ limit: '10kb' }));

app.get('/health', (req, res) => {
  res.status(200).json({ status: 'ok' });
});

app.use('/api', detectionRoutes);

app.use(notFound);
app.use(errorHandler);

export default app;
