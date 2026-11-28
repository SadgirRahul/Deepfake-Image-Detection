import { Router } from 'express';

import { analyzeImage, deleteImage } from '../controllers/detection.controller.js';
import {
  getModelMetrics,
  getModelVersion,
  getValidationLogs,
  recordConsent,
} from '../controllers/system.controller.js';
import { requireAdmin } from '../middleware/requireAdmin.js';
import { uploadImage } from '../middleware/uploadImage.js';

const router = Router();

router.post('/detection/analyze', uploadImage, analyzeImage);
// Kept for clients built against the original endpoint.
router.post('/analyze', uploadImage, analyzeImage);
router.delete('/images/:id', deleteImage);

router.get('/model/version', getModelVersion);
router.get('/model-metrics', getModelMetrics);
router.post('/consent', recordConsent);
router.get('/validation-logs', requireAdmin, getValidationLogs);

export default router;
