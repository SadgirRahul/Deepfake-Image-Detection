import { useCallback, useEffect, useRef, useState } from 'react';

import { analyzeImage, deleteImage, fetchModelMetrics } from './api/deepfakeApi';
import AnalysisReport from './components/AnalysisReport';
import AnalyzeSection from './components/AnalyzeSection';
import HistoryPanel from './components/HistoryPanel';
import Navbar from './components/Navbar';
import { createThumbnail, loadHistory, saveHistory } from './utils/historyStore';
import { validateImageFile } from './utils/imageValidation';

function newId() {
  return window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function App() {
  const [activeTab, setActiveTab] = useState('analyze');
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [result, setResult] = useState(null);
  const [checkedAt, setCheckedAt] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [validating, setValidating] = useState(false);
  const [history, setHistory] = useState(loadHistory);
  const [modelMetrics, setModelMetrics] = useState(null);

  const abortRef = useRef(null);
  const selectionRef = useRef(0);

  useEffect(() => {
    fetchModelMetrics().then(setModelMetrics).catch(() => setModelMetrics(null));
  }, []);

  // Release the object URL of the previous preview.
  useEffect(() => () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
  }, [previewUrl]);

  const updateHistory = useCallback((updater) => {
    setHistory((current) => saveHistory(updater(current)));
  }, []);

  const resetAnalysis = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setResult(null);
    setError('');
    setLoading(false);
  }, []);

  /** FR-1 / FR-2 / FR-9: show the image immediately, then validate it. */
  const handleFileSelected = useCallback(async (selected) => {
    const token = selectionRef.current + 1;
    selectionRef.current = token;
    resetAnalysis();
    setActiveTab('analyze');

    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setValidating(true);

    const message = await validateImageFile(selected);
    if (selectionRef.current !== token) {
      return;
    }
    setValidating(false);
    if (message) {
      setFile(null);
      setPreviewUrl('');
      setError(message);
    }
  }, [resetAnalysis]);

  /** FR-3 … FR-6 */
  const handleAnalyze = useCallback(async () => {
    if (!file) {
      setError('Please choose an image first.');
      return;
    }
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError('');
    setResult(null);

    try {
      const analysis = await analyzeImage(file, { signal: controller.signal });
      if (controller.signal.aborted) {
        return;
      }
      const timestamp = new Date().toISOString();
      setResult(analysis);
      setCheckedAt(new Date(timestamp).toLocaleString());

      // History works without a thumbnail; never report it as a failed analysis.
      const thumbnail = await createThumbnail(previewUrl).catch(() => '');
      updateHistory((current) => [{
        id: newId(),
        timestamp,
        category: analysis.category,
        confidence: analysis.confidence,
        fileName: file.name,
        thumbnail,
      }, ...current]);
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(err.message);
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setLoading(false);
      }
    }
  }, [file, previewUrl, updateHistory]);

  /** FR-8: one click back to the initial state. */
  const handleClear = useCallback(() => {
    selectionRef.current += 1;
    deleteImage(result?.imageId);
    resetAnalysis();
    setValidating(false);
    setFile(null);
    setPreviewUrl('');
    setCheckedAt('');
    setActiveTab('analyze');
  }, [resetAnalysis, result]);

  const deleteHistoryEntry = useCallback((id) => {
    updateHistory((current) => current.filter((entry) => entry.id !== id));
  }, [updateHistory]);

  const clearHistory = useCallback(() => {
    updateHistory(() => []);
  }, [updateHistory]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-[60] focus:rounded focus:bg-white focus:px-3 focus:py-2 focus:text-slate-900">
        Skip to content
      </a>
      <Navbar
        activeTab={activeTab}
        reportAvailable={Boolean(result)}
        historyCount={history.length}
        setActiveTab={setActiveTab}
      />
      <main id="main" className="pb-10">
        {activeTab === 'analyze' && (
          <AnalyzeSection
            previewUrl={previewUrl}
            hasImage={Boolean(file)}
            loading={loading}
            validating={validating}
            result={result}
            error={error}
            onFileSelected={handleFileSelected}
            onAnalyze={handleAnalyze}
            onClear={handleClear}
            onOpenReport={() => setActiveTab('report')}
          />
        )}
        {activeTab === 'report' && (
          <AnalysisReport result={result} checkedAt={checkedAt} modelMetrics={modelMetrics} />
        )}
        {activeTab === 'history' && (
          <HistoryPanel entries={history} onDelete={deleteHistoryEntry} onClearAll={clearHistory} />
        )}
      </main>
    </div>
  );
}

export default App;
