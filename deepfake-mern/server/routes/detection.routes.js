import { Router } from 'express';

import { analyzeImage, deleteImage } from '../controllers/detection.controller.js';
import {
  getModelMetrics,
  getModelVersion,
  getValidationLogs,
  recordConsent,
} from '../controllers/system.controller.js';
import { authenticateApiKey } from '../middleware/authenticateApiKey.js';
import { requireAdmin } from '../middleware/requireAdmin.js';
import { uploadImage } from '../middleware/uploadImage.js';

const router = Router();

// Every API endpoint needs the client's API key; checked before the upload is accepted.
router.post('/detection/analyze', authenticateApiKey, uploadImage, analyzeImage);
// Kept for clients built against the original endpoint.
router.post('/analyze', authenticateApiKey, uploadImage, analyzeImage);
router.delete('/images/:id', authenticateApiKey, deleteImage);

router.get('/model/version', authenticateApiKey, getModelVersion);
router.get('/model-metrics', authenticateApiKey, getModelMetrics);
router.post('/consent', authenticateApiKey, recordConsent);
router.get('/validation-logs', requireAdmin, getValidationLogs);

export default router;
