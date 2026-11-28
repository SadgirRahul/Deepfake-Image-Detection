import { CATEGORY_META } from '../utils/constants';

const FEATURES = [
  {
    key: 'heatmap',
    name: 'Suspicious regions',
    description: 'The checked image with red where signs of manipulation are strongest. Stronger red means more suspicious.',
  },
  {
    key: 'ela',
    name: 'Error Level Analysis',
    description: 'Re-saves the image and shows where it changes most. Edited areas often stand out as brighter patches.',
  },
  {
    key: 'fft',
    name: 'Frequency spectrum',
    description: 'Shows repeating patterns in the image. AI-generated pictures often have unusual grid-like or star-shaped patterns here.',
  },
  {
    key: 'edges',
    name: 'Edge map',
    description: 'Outlines in the image. Blurry or broken outlines around faces or objects can be a sign of editing.',
  },
  {
    key: 'gradcam',
    name: 'Model attention',
    description: 'Where the detection model looked most when making its decision.',
  },
];

function downloadDataUrl(dataUrl, fileName) {
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = fileName;
  link.click();
}

function downloadTextReport(result, checkedAt) {
  const lines = [
    'DeepFake Image Detector report',
    `Checked: ${checkedAt}`,
    `Result: ${result.category}`,
    `Confidence: ${Math.round(result.confidence)}%`,
    '',
    result.explanation,
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
  const url = URL.createObjectURL(blob);
  downloadDataUrl(url, 'deepfake-report.txt');
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function MetricsList({ metrics }) {
  if (!metrics) {
    return <p className="text-sm text-slate-300">Model metrics are not available.</p>;
  }
  const rows = [
    ['Overall accuracy', metrics.overall_accuracy],
    ['Real images recognised', metrics.real_accuracy],
    ['Manipulated images recognised', metrics.fake_accuracy],
    ['AUC-ROC', metrics.auc_roc],
  ];
  return (
    <dl className="grid gap-3 sm:grid-cols-2">
      {rows.map(([label, value]) => (
        <div key={label} className="rounded-lg border border-slate-700 bg-slate-950/50 p-3">
          <dt className="text-xs text-slate-300">{label}</dt>
          <dd className="text-lg font-semibold text-slate-100">{value != null ? `${value}%` : '—'}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Detailed view of the last result: every forensic map, explained in plain words. */
function AnalysisReport({ result, checkedAt, modelMetrics }) {
  if (!result) {
    return null;
  }
  const meta = CATEGORY_META[result.category];

  return (
    <section className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6" aria-labelledby="report-heading">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 id="report-heading" className="text-xl font-bold text-white">Detailed report</h1>
          <p className={`mt-1 inline-block rounded-full border px-3 py-1 text-sm font-semibold ${meta.tone}`}>
            {result.category} · {Math.round(result.confidence)}% confidence
          </p>
        </div>
        <button
          type="button"
          onClick={() => downloadTextReport(result, checkedAt)}
          className="rounded-xl border border-slate-500 px-4 py-2 text-sm font-semibold text-slate-100 hover:bg-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300"
        >
          Download report
        </button>
      </header>

      <p className="rounded-xl border border-slate-700 bg-slate-900 p-4 text-sm leading-relaxed text-slate-100">
        {result.explanation}
      </p>

      <div className="grid gap-6 md:grid-cols-2">
        {FEATURES.map((feature) => {
          const src = result.visualizations[feature.key];
          const descriptionId = `feature-${feature.key}-description`;
          return (
            <article key={feature.key} className="rounded-2xl border border-slate-700 bg-slate-900 p-4 shadow-xl">
              <div className="flex items-start justify-between gap-3">
                <h2 className="text-base font-semibold text-slate-100">{feature.name}</h2>
                <button
                  type="button"
                  onClick={() => downloadDataUrl(src, `${feature.key}.png`)}
                  disabled={!src}
                  className="rounded-lg border border-slate-500 px-2 py-1 text-xs font-semibold text-slate-100 hover:bg-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300 disabled:cursor-not-allowed disabled:opacity-60"
                  aria-label={`Download ${feature.name} image`}
                >
                  Download
                </button>
              </div>
              <p id={descriptionId} className="mt-1 text-sm text-slate-300">{feature.description}</p>
              <div className="mt-3 flex aspect-[4/3] items-center justify-center rounded-lg border border-slate-800 bg-slate-950">
                {src ? (
                  <img src={src} alt={feature.name} aria-describedby={descriptionId} className="h-full w-full rounded-lg object-contain" />
                ) : (
                  <span className="text-sm text-slate-300">Not available</span>
                )}
              </div>
            </article>
          );
        })}
      </div>

      <section className="rounded-2xl border border-slate-700 bg-slate-900 p-4" aria-labelledby="metrics-heading">
        <h2 id="metrics-heading" className="mb-3 text-base font-semibold text-slate-100">How accurate is the model?</h2>
        <MetricsList metrics={modelMetrics} />
        <p className="mt-3 text-xs text-slate-300">
          Measured on the project test set. Results are estimates, not proof.
        </p>
      </section>
    </section>
  );
}

export default AnalysisReport;
