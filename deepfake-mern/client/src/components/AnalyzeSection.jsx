import ImageInput from './ImageInput';
import PrivacyNotice from './PrivacyNotice';
import ProcessingIndicator from './ProcessingIndicator';
import ResultPanel from './ResultPanel';

const card = 'rounded-2xl border border-slate-700 bg-slate-900 p-4 shadow-xl sm:p-5';

function AnalyzeSection({
  previewUrl,
  hasImage,
  loading,
  validating,
  result,
  error,
  onFileSelected,
  onAnalyze,
  onClear,
  onOpenReport,
}) {
  return (
    <section className="mx-auto grid w-full max-w-6xl gap-6 px-4 py-6 lg:grid-cols-2" aria-label="Check an image">
      <div className={card}>
        <h1 className="mb-4 text-xl font-bold text-white">Is this image real?</h1>

        <ImageInput previewUrl={previewUrl} disabled={loading} onFileSelected={onFileSelected} />

        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <button
            type="button"
            onClick={onAnalyze}
            disabled={!hasImage || loading || validating}
            className="w-full rounded-xl bg-blue-600 px-5 py-3 text-base font-semibold text-white shadow-lg transition hover:bg-blue-500 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300 disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-300"
          >
            Check Image
          </button>
          <button
            type="button"
            onClick={onClear}
            disabled={!hasImage && !result && !error}
            className="w-full rounded-xl border border-slate-500 px-5 py-3 text-base font-semibold text-slate-100 transition hover:bg-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300 disabled:cursor-not-allowed disabled:opacity-60"
          >
            Clear
          </button>
        </div>

        {loading && <ProcessingIndicator />}

        {error && (
          <div role="alert" className="mt-4 rounded-lg border border-rose-400 bg-rose-950 px-3 py-2 text-sm font-medium text-rose-100">
            {error}
          </div>
        )}

        <PrivacyNotice />
      </div>

      <div className={card}>
        {result ? (
          <ResultPanel result={result} previewUrl={previewUrl} onOpenReport={onOpenReport} />
        ) : (
          <div className="flex min-h-[240px] flex-col items-center justify-center gap-2 rounded-2xl border border-slate-700 p-6 text-center text-slate-200 lg:min-h-[360px]">
            <p className="text-base font-semibold">No result yet</p>
            <p className="text-sm text-slate-300">
              Choose or take a photo, then press <strong>Check Image</strong>. You will get one of:
              Likely Real, Likely AI-Generated, Likely Edited or Result Unclear.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}

export default AnalyzeSection;
