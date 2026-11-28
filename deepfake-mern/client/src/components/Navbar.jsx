const TABS = [
  { id: 'analyze', label: 'Check' },
  { id: 'report', label: 'Report' },
  { id: 'history', label: 'History' },
];

function Navbar({ activeTab, reportAvailable, historyCount, setActiveTab }) {
  return (
    <header className="sticky top-0 z-50 border-b border-white/10 bg-slate-900/95 backdrop-blur">
      <nav className="mx-auto flex w-full max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3" aria-label="Main">
        <div className="flex items-center gap-2 text-white">
          <svg viewBox="0 0 32 32" fill="none" strokeWidth="1.8" stroke="#60a5fa" className="h-8 w-8" aria-hidden="true">
            <path d="M16 3.5 6.5 7.2v7.1c0 5 3.6 9.6 9.5 11.1 5.9-1.5 9.5-6.1 9.5-11.1V7.2L16 3.5Z" />
            <path d="m11.5 15.5 3 3 6-6" />
          </svg>
          <span className="text-base font-semibold">DeepFake Detector</span>
        </div>

        <ul className="flex items-center gap-1 rounded-xl border border-white/10 bg-slate-800 p-1">
          {TABS.map((tab) => {
            const disabled = tab.id === 'report' && !reportAvailable;
            const active = activeTab === tab.id;
            return (
              <li key={tab.id}>
                <button
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  disabled={disabled}
                  aria-current={active ? 'page' : undefined}
                  className={`rounded-lg px-3 py-2 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-300 sm:px-5 ${
                    active
                      ? 'bg-blue-600 text-white'
                      : 'text-slate-200 hover:bg-slate-700 disabled:cursor-not-allowed disabled:text-slate-400 disabled:hover:bg-transparent'
                  }`}
                >
                  {tab.label}
                  {tab.id === 'history' && historyCount > 0 && (
                    <span className="ml-1 text-xs">({historyCount})</span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}

export default Navbar;
