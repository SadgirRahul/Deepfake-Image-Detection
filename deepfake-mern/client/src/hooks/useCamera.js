import { useCallback, useEffect, useRef, useState } from 'react';

function cameraErrorMessage(err) {
  switch (err?.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission was denied. Allow camera access in your browser settings, or upload an image instead.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No camera was found on this device.';
    case 'NotReadableError':
      return 'The camera is being used by another app.';
    default:
      return 'Unable to start the camera.';
  }
}

/**
 * FR-2: ask for camera permission only when `active` is true, stream into
 * the returned video ref, and capture a still JPEG.
 */
export function useCamera(active) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [error, setError] = useState('');
  const [ready, setReady] = useState(false);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setReady(false);
  }, []);

  useEffect(() => {
    if (!active) {
      stop();
      setError('');
      return undefined;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(window.isSecureContext
        ? 'This browser does not support camera access.'
        : 'Camera access needs a secure (HTTPS) connection.');
      return undefined;
    }

    let cancelled = false;
    setError('');
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: 'environment' }, audio: false })
      .then(async (stream) => {
        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        setReady(true);
      })
      .catch((err) => {
        if (!cancelled) {
          stop();
          setError(cameraErrorMessage(err));
        }
      });

    return () => {
      cancelled = true;
      stop();
    };
  }, [active, stop]);

  /** Resolves to a JPEG File of the current frame, or null. */
  const capture = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !ready || !video.videoWidth) {
      return null;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return null;
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
    return blob ? new File([blob], `camera-${Date.now()}.jpg`, { type: 'image/jpeg' }) : null;
  }, [ready]);

  return { videoRef, error, ready, capture };
}
