// Express recognises error handlers by their four parameters, so `next` must stay.
// eslint-disable-next-line no-unused-vars
export function errorHandler(err, req, res, next) {
  const statusCode = err.statusCode || 500;

  if (statusCode >= 500) {
    console.error(`[error] ${req.method} ${req.originalUrl} (${req.id}): ${err.stack || err.message}`);
  }

  // Never leak internals: only errors marked `expose` (or 4xx) reach the client as-is.
  const isPublic = statusCode < 500 || err.expose === true;
  res.status(statusCode).json({
    code: isPublic && err.code ? err.code : (statusCode >= 500 ? 'INTERNAL_ERROR' : 'BAD_REQUEST'),
    message: isPublic ? err.message : 'Something went wrong. Please try again.',
    requestId: req.id,
  });
}
