import { useRef, useState } from 'react';

import { useCamera } from '../hooks/useCamera';
import { ACCEPTED_EXTENSIONS, ACCEPTED_MIME_TYPES } from '../utils/constants';

const ACCEPT_ATTR = [...ACCEPTED_MIME_TYPES, ...ACCEPTED_EXTENSIONS].join(',');

const modeButton = (active) => `flex-1 rounded-full px-4 py-2 text-sm font-semibold transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300 ${
  active ? 'bg-blue-600 text-white' : 'text-slate-200 hover:bg-slate-800'
}`;

/**
 * FR-1 (upload / drag and drop) and FR-2 (camera capture). Shows the chosen
 * image; hands the File to `onFileSelected` for validation.
 */
function ImageInput({ previewUrl, disabled, onFileSelected }) {
  const fileInputRef = useRef(null);
  const [mode, setMode] = useState('upload');
  const [isDragging, setIsDragging] = useState(false);
  const camera = useCamera(mode === 'camera' && !previewUrl);

  const openPicker = () => fileInputRef.current?.click();

  const pickFile = (file) => {
    if (file) {
      onFileSelected(file, 'upload');
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const onCapture = async () => {
    const file = await camera.capture();
    if (file) {
      onFileSelected(file, 'camera');
    }
  };

  return (
    <div>
      <div className="mb-4 flex rounded-full border border-slate-600 bg-slate-950/60 p-1" role="group" aria-label="Image source">
        <button type="button" aria-pressed={mode === 'upload'} className={modeButton(mode === 'upload')} onClick={() => setMode('upload')}>
          Upload image
        </button>
        <button type="button" aria-pressed={mode === 'camera'} className={modeButton(mode === 'camera')} onClick={() => setMode('camera')}>
          Use camera
        </button>
      </div>

      {previewUrl ? (
        <div className="flex min-h-[240px] items-center justify-center rounded-2xl border border-slate-600 bg-slate-950 p-3 sm:min-h-[320px]">
          <img src={previewUrl} alt="Image selected for checking" className="max-h-[300px] w-full rounded-xl object-contain" />
        </div>
      ) : mode === 'upload' ? (
        <button
          type="button"
          onClick={openPicker}
          disabled={disabled}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setIsDragging(false);
            pickFile(event.dataTransfer.files?.[0]);
          }}
          className={`flex min-h-[240px] w-full flex-col items-center justify-center gap-3 rounded-2xl border-2 border-dashed p-4 text-center transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300 sm:min-h-[320px] ${
            isDragging ? 'border-sky-300 bg-slate-800/60' : 'border-slate-500 hover:border-sky-400'
          }`}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-10 w-10 text-sky-300" aria-hidden="true">
            <path d="M12 16V4" />
            <path d="m7 9 5-5 5 5" />
            <path d="M20 16.5a3.5 3.5 0 0 1-3.5 3.5h-9A3.5 3.5 0 0 1 4 16.5" />
          </svg>
          <span className="text-base font-semibold text-slate-100">Choose an image or drop it here</span>
          <span className="text-sm text-slate-300">JPEG, PNG or WebP, up to 10 MB</span>
        </button>
      ) : (
        <div className="flex min-h-[240px] flex-col items-center justify-center gap-3 rounded-2xl border border-slate-600 bg-slate-950 p-3 sm:min-h-[320px]">
          {camera.error ? (
            <p role="alert" className="text-center text-sm text-rose-200">{camera.error}</p>
          ) : (
            <>
              <video ref={camera.videoRef} className="max-h-[300px] w-full rounded-xl object-contain" playsInline muted autoPlay aria-label="Camera preview" />
              {!camera.ready && <p className="text-sm text-slate-300">Waiting for camera permission…</p>}
            </>
          )}
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept={ACCEPT_ATTR}
        className="sr-only"
        tabIndex={-1}
        aria-hidden="true"
        onChange={(event) => pickFile(event.target.files?.[0])}
      />

      {mode === 'camera' && !previewUrl && (
        <button
          type="button"
          onClick={onCapture}
          disabled={disabled || !camera.ready}
          className="mt-4 w-full rounded-xl border border-slate-500 bg-slate-800 px-5 py-3 text-sm font-semibold text-slate-100 transition hover:bg-slate-700 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300 disabled:cursor-not-allowed disabled:opacity-60"
        >
          Take photo
        </button>
      )}
    </div>
  );
}

export default ImageInput;
