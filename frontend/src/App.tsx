import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  BookOpenCheck,
  ClipboardCheck,
  Database,
  Settings,
  ShieldCheck,
  X,
} from 'lucide-react';
import { api } from './api';
import { BenchmarkLab } from './components/BenchmarkLab';
import { CatalogueExplorer } from './components/CatalogueExplorer';
import { ExperimentsDashboard } from './components/ExperimentsDashboard';
import { FactCheckDesk } from './components/FactCheckDesk';
import { JournalistReviewStudio } from './components/JournalistReviewStudio';

type TabId = 'desk' | 'catalogue' | 'benchmark' | 'experiments' | 'review';

export function App() {
  const [tab, setTab] = useState<TabId>('desk');
  const [deskClaim, setDeskClaim] = useState<string | undefined>(undefined);
  const [health, setHealth] = useState<{
    tables_count: number;
    benchmark_claims_count: number;
    llm_provider: string;
  } | null>(null);
  const [showLlmModal, setShowLlmModal] = useState(false);

  // LLM config state
  const [provider, setProvider] = useState('builtin');
  const [apiBase, setApiBase] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [model, setModel] = useState('Qwen/Qwen2.5-7B-Instruct');
  const [llmStatus, setLlmStatus] = useState<string | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => null);
    api
      .getLlmSettings()
      .then((s) => {
        setProvider(s.provider);
        setApiBase(s.api_base);
        setModel(s.model);
      })
      .catch(() => null);
  }, []);

  const handleSaveLlm = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await api.updateLlmSettings({ provider, api_base: apiBase, api_key: apiKey, model });
    setLlmStatus(String(res.connection_test.message || res.connection_test.status));
    api.health().then(setHealth).catch(() => null);
  };

  const navItems: Array<{ id: TabId; label: string; shortLabel: string; Icon: React.FC<{ className?: string }> }> = [
    { id: 'desk', label: 'Fact-Check Desk', shortLabel: 'Desk', Icon: ShieldCheck },
    { id: 'catalogue', label: 'Data Catalogue', shortLabel: 'Catalogue', Icon: Database },
    { id: 'benchmark', label: 'Benchmark & Traps', shortLabel: 'Benchmark', Icon: BookOpenCheck },
    { id: 'experiments', label: 'Experiments (E1–E6)', shortLabel: 'Experiments', Icon: BarChart3 },
    { id: 'review', label: 'Journalist Study (E7)', shortLabel: 'Study (E7)', Icon: ClipboardCheck },
  ];

  return (
    <div className="min-h-screen flex flex-col">
      {/* Editorial Top Masthead */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="w-8 h-8 rounded-lg bg-slate-900 text-white flex items-center justify-center font-serif font-bold text-base shadow-sm">
              S
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-serif text-lg font-bold tracking-tight text-slate-900">SemakAngka</span>
                <span className="hidden xl:inline-block px-2 py-0.5 text-[10px] font-mono font-semibold rounded bg-indigo-50 text-indigo-800 border border-indigo-200">
                  StatCheck-PoT v1.0
                </span>
              </div>
              <div className="text-[11px] text-slate-500 hidden xl:block">
                Execution-Verified Numeric Fact-Checking for Newsrooms
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 flex-wrap justify-center">
            {navItems.map(({ id, label, shortLabel, Icon }) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`px-2.5 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap transition ${
                  tab === id
                    ? 'bg-slate-900 text-white shadow-sm'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span className="hidden lg:inline">{label}</span>
                <span className="lg:hidden">{shortLabel}</span>
              </button>
            ))}
          </nav>

          <button
            onClick={() => setShowLlmModal(true)}
            className="p-2 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-600 hover:text-slate-900 transition shrink-0"
            title="Engine & Local LLM / vLLM Settings"
          >
            <Settings className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {tab === 'desk' && <FactCheckDesk initialClaim={deskClaim} />}
        {tab === 'catalogue' && <CatalogueExplorer />}
        {tab === 'benchmark' && (
          <BenchmarkLab
            onVerifyInDesk={(claim) => {
              setDeskClaim(claim);
              setTab('desk');
            }}
          />
        )}
        {tab === 'experiments' && <ExperimentsDashboard />}
        {tab === 'review' && <JournalistReviewStudio />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white mt-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <div>
            <strong>SemakAngka</strong> · Retrieval-Grounded, Execution-Verified Program-of-Thought Agent (OpenDOSM · BNM · World Bank · IMF)
          </div>
          <div className="font-mono text-[11px]">
            {health
              ? `${health.tables_count} Official Tables · ${health.benchmark_claims_count} Benchmark Claims · Engine: ${health.llm_provider}`
              : 'Connecting to backend...'}
          </div>
        </div>
      </footer>

      {/* Optional External LLM / vLLM Settings Modal */}
      {showLlmModal && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-sm flex items-center justify-center p-4">
          <form onSubmit={handleSaveLlm} className="bg-white rounded-2xl border border-slate-200 max-w-md w-full p-6 space-y-4 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="font-serif text-lg font-bold text-slate-900">LLM Engine Configuration</h3>
              <button type="button" onClick={() => setShowLlmModal(false)}>
                <X className="w-4 h-4 text-slate-500" />
              </button>
            </div>
            <p className="text-xs text-slate-600">
              SemakAngka runs out-of-the-box with its built-in Zero-API bilingual engine, or you can connect a local vLLM
              (Qwen2.5-7B / Llama-3.1) or OpenAI-compatible API endpoint.
            </p>
            <div className="space-y-3 text-xs">
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Provider</label>
                <select
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg border border-slate-300"
                >
                  <option value="builtin">Built-In Zero-API Engine (Default)</option>
                  <option value="vllm">Local vLLM Server (OpenAI-compatible)</option>
                  <option value="openai">OpenAI / Compatible Reasoning API</option>
                  <option value="ollama">Local Ollama</option>
                </select>
              </div>
              {provider !== 'builtin' && (
                <>
                  <div>
                    <label className="block font-semibold text-slate-700 mb-1">API Base URL</label>
                    <input
                      value={apiBase}
                      onChange={(e) => setApiBase(e.target.value)}
                      placeholder="http://localhost:8001/v1"
                      className="w-full px-3 py-2 rounded-lg border border-slate-300 font-mono"
                    />
                  </div>
                  <div>
                    <label className="block font-semibold text-slate-700 mb-1">Model Name</label>
                    <input
                      value={model}
                      onChange={(e) => setModel(e.target.value)}
                      placeholder="Qwen/Qwen2.5-7B-Instruct"
                      className="w-full px-3 py-2 rounded-lg border border-slate-300 font-mono"
                    />
                  </div>
                  <div>
                    <label className="block font-semibold text-slate-700 mb-1">API Key (optional for local vLLM)</label>
                    <input
                      type="password"
                      value={apiKey}
                      onChange={(e) => setApiKey(e.target.value)}
                      placeholder="sk-..."
                      className="w-full px-3 py-2 rounded-lg border border-slate-300 font-mono"
                    />
                  </div>
                </>
              )}
            </div>
            {llmStatus && (
              <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-700">
                {llmStatus}
              </div>
            )}
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowLlmModal(false)}
                className="px-3.5 py-2 rounded-lg border border-slate-200 text-xs font-semibold text-slate-700"
              >
                Close
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-lg bg-slate-900 text-white text-xs font-semibold"
              >
                Save &amp; Test
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default App;
