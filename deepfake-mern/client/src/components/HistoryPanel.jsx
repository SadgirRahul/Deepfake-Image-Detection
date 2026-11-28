import { CATEGORY_META, HISTORY_LIMIT } from '../utils/constants';

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

/** FR-7: the last 50 results, stored only in this browser. */
function HistoryPanel({ entries, onDelete, onClearAll }) {
  const confirmClear = () => {
    if (window.confirm('Delete your whole history? This cannot be undone.')) {
      onClearAll();
    }
  };

  return (
    <section className="mx-auto w-full max-w-4xl px-4 py-6" aria-labelledby="history-heading">
      <header className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 id="history-heading" className="text-xl font-bold text-white">History</h1>
          <p className="text-sm text-slate-300">
            Your last {HISTORY_LIMIT} checks, saved only in this browser.
          </p>
        </div>
        <button
          type="button"
          onClick={confirmClear}
          disabled={entries.length === 0}
          className="rounded-xl border border-rose-400 px-4 py-2 text-sm font-semibold text-rose-100 hover:bg-rose-950 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300 disabled:cursor-not-allowed disabled:opacity-60"
        >
          Clear history
        </button>
      </header>

      {entries.length === 0 ? (
        <p className="rounded-xl border border-slate-700 bg-slate-900 p-6 text-center text-slate-200">
          No checks yet.
        </p>
      ) : (
        <ul className="space-y-3">
          {entries.map((entry) => {
            const meta = CATEGORY_META[entry.category] || CATEGORY_META['Result Unclear'];
            return (
              <li key={entry.id} className="flex items-center gap-3 rounded-xl border border-slate-700 bg-slate-900 p-3">
                {entry.thumbnail ? (
                  <img src={entry.thumbnail} alt="" className="h-14 w-14 shrink-0 rounded-lg object-cover" />
                ) : (
                  <span className="h-14 w-14 shrink-0 rounded-lg bg-slate-800" aria-hidden="true" />
                )}
                <div className="min-w-0 flex-1">
                  <p className={`inline-block rounded-full border px-2 py-0.5 text-sm font-semibold ${meta.tone}`}>
                    {entry.category}
                  </p>
                  <p className="mt-1 text-sm text-slate-100">{Math.round(entry.confidence)}% confidence</p>
                  <p className="truncate text-xs text-slate-300">
                    <time dateTime={entry.timestamp}>{formatTime(entry.timestamp)}</time>
                    {entry.fileName ? ` · ${entry.fileName}` : ''}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onDelete(entry.id)}
                  className="shrink-0 rounded-lg border border-slate-500 px-3 py-1 text-sm text-slate-100 hover:bg-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300"
                  aria-label={`Delete history entry from ${formatTime(entry.timestamp)}`}
                >
                  Delete
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

export default HistoryPanel;
