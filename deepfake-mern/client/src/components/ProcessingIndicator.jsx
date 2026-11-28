import { useEffect, useState } from 'react';

const STEPS = ['Uploading securely', 'Checking compression traces', 'Running the detection model', 'Preparing the heatmap'];

/**
 * FR-3: shown as soon as "Check Image" is pressed. Progress is estimated
 * (the server does not stream progress) and eases towards 95 %.
 */
function ProcessingIndicator() {
  const [progress, setProgress] = useState(5);

  useEffect(() => {
    const id = setInterval(() => {
      setProgress((value) => Math.min(95, value + (95 - value) * 0.12));
    }, 250);
    return () => clearInterval(id);
  }, []);

  const step = STEPS[Math.min(STEPS.length - 1, Math.floor((progress / 100) * STEPS.length))];

  return (
    <div className="mt-4 rounded-xl border border-sky-400/40 bg-sky-500/10 p-4" role="status" aria-live="polite">
      <div className="mb-2 flex items-center justify-between text-sm text-sky-100">
        <span className="flex items-center gap-2">
          <span className="spinner h-4 w-4 rounded-full border-2 border-sky-200 border-t-transparent" aria-hidden="true" />
          Analysing image… {step}
        </span>
        <span aria-hidden="true">{Math.round(progress)}%</span>
      </div>
      <div
        className="h-2 overflow-hidden rounded-full bg-slate-800"
        role="progressbar"
        aria-label="Analysis progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(progress)}
        aria-valuetext={step}
      >
        <div className="progress-fill h-2 rounded-full bg-sky-400 transition-[width] duration-300" style={{ width: `${progress}%` }} />
      </div>
    </div>
  );
}

export default ProcessingIndicator;
