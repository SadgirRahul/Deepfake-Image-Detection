import { useEffect, useState } from 'react';

import { recordConsent } from '../api/deepfakeApi';

const CONSENT_KEY = 'deepfake-detector-training-consent';

function readConsent() {
  try {
    return window.localStorage.getItem(CONSENT_KEY) === 'true';
  } catch {
    return false;
  }
}

/**
 * NFR-3 / NFR-7: explains how images are handled and records the user's
 * opt-in choice about model training (off by default).
 */
function PrivacyNotice() {
  const [consent, setConsent] = useState(false);

  useEffect(() => {
    setConsent(readConsent());
  }, []);

  const onChange = (event) => {
    const value = event.target.checked;
    setConsent(value);
    try {
      window.localStorage.setItem(CONSENT_KEY, String(value));
    } catch {
      // Not persisted; the server record below still applies.
    }
    recordConsent(value).catch(() => {});
  };

  return (
    <details className="mt-4 rounded-lg border border-slate-700 bg-slate-950/50 p-3 text-sm text-slate-200">
      <summary className="cursor-pointer font-semibold text-slate-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300">
        Privacy: how your image is handled
      </summary>
      <ul className="mt-2 list-disc space-y-1 pl-5">
        <li>Your image is sent over an encrypted connection and deleted from the server as soon as the check finishes.</li>
        <li>Your history is stored only in this browser. You can delete it at any time.</li>
        <li>Images are never used to train the model unless you allow it below.</li>
      </ul>
      <label className="mt-3 flex items-start gap-2">
        <input type="checkbox" checked={consent} onChange={onChange} className="mt-1 h-4 w-4" />
        <span>
          Allow my images to be used to improve the model (optional). Today no images are kept
          either way; your choice is recorded for any future training.
        </span>
      </label>
    </details>
  );
}

export default PrivacyNotice;
