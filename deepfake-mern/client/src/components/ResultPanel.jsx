import { useState } from 'react';

import { CATEGORY_META, CONFIDENCE_THRESHOLD, UNCLEAR } from '../utils/constants';

/** FR-6: explains the red overlay. */
function HeatmapLegend() {
  return (
    <div className="mt-2 flex items-center gap-3 text-xs text-slate-200">
      <span>Less suspicious</span>
      <span className="h-2 flex-1 rounded-full bg-gradient-to-r from-transparent via-red-400/60 to-red-600" aria-hidden="true" />
      <span>More suspicious</span>
    </div>
  );
}

/**
 * FR-4 / FR-5 / FR-6: the category, its confidence, the heatmap overlay and
 * a plain-language explanation.
 */
function ResultPanel({ result, previewUrl, onOpenReport }) {
  const [showHeatmap, setShowHeatmap] = useState(true);
  const meta = CATEGORY_META[result.category];
  const heatmap = result.visualizations.heatmap;
  const imageSrc = showHeatmap && heatmap ? heatmap : previewUrl;

  return (
    <section aria-labelledby="result-heading" className="space-y-5">
      <div className={`rounded-2xl border-2 p-5 text-center ${meta.tone}`}>
        <h2 id="result-heading" className="text-sm font-semibold uppercase tracking-widest text-slate-200">Result</h2>
        <p className="mt-2 text-3xl font-extrabold sm:text-4xl">
          <span aria-hidden="true">{meta.icon} </span>{result.category}
        </p>
        <p className="mt-2 text-sm text-slate-100">{meta.summary}</p>
      </div>

      <div>
        <div className="mb-2 flex items-center justify-between text-sm text-slate-100">
          <span id="confidence-label">Confidence</span>
          <span className="text-lg font-bold">{Math.round(result.confidence)}%</span>
        </div>
        <div
          className="relative h-3 rounded-full bg-slate-800"
          role="meter"
          aria-labelledby="confidence-label"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(result.confidence)}
        >
          <div className={`h-3 rounded-full ${meta.bar}`} style={{ width: `${result.confidence}%` }} />
          <span
            className="absolute -top-1 h-5 w-0.5 bg-slate-100"
            style={{ left: `${CONFIDENCE_THRESHOLD}%` }}
            aria-hidden="true"
          />
        </div>
        <p className="mt-2 text-xs text-slate-300">
          {result.category === UNCLEAR
            ? `Below ${CONFIDENCE_THRESHOLD}% the system does not give a definite answer.`
            : `Answers need at least ${CONFIDENCE_THRESHOLD}% confidence (white mark).`}
        </p>
      </div>

      <figure>
        <div className="flex items-center justify-between gap-2">
          <figcaption className="text-sm font-semibold text-slate-100">Suspicious regions</figcaption>
          {heatmap && (
            <button
              type="button"
              aria-pressed={showHeatmap}
              onClick={() => setShowHeatmap((value) => !value)}
              className="rounded-lg border border-slate-500 px-3 py-1 text-xs font-semibold text-slate-100 hover:bg-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300"
            >
              {showHeatmap ? 'Show original' : 'Show heatmap'}
            </button>
          )}
        </div>
        <div className="mt-2 flex items-center justify-center rounded-xl border border-slate-700 bg-slate-950 p-2">
          <img
            src={imageSrc}
            alt={showHeatmap && heatmap
              ? `Heatmap: stronger red marks more suspicious areas, mainly ${result.suspiciousRegion || 'none'}`
              : 'Checked image'}
            className="max-h-[280px] w-full rounded-lg object-contain"
          />
        </div>
        {showHeatmap && heatmap && <HeatmapLegend />}
      </figure>

      <div className="rounded-xl border border-slate-600 bg-slate-800/60 p-4">
        <h3 className="text-sm font-semibold text-slate-100">What this means</h3>
        <p className="mt-2 text-sm leading-relaxed text-slate-100">{result.explanation}</p>
      </div>

      <p className="text-xs text-slate-300">Checked in {(result.inferenceTimeMs / 1000).toFixed(1)} s</p>

      <button
        type="button"
        onClick={onOpenReport}
        className="w-full rounded-xl border border-sky-400/50 bg-sky-500/10 px-3 py-2 text-sm font-semibold text-sky-100 transition hover:bg-sky-500/20 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300"
      >
        View detailed report
      </button>
    </section>
  );
}

export default ResultPanel;
