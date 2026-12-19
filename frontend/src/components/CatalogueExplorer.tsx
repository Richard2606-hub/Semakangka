import React, { useEffect, useState } from 'react';
import { Database, ExternalLink, FileSpreadsheet, Plus, Search, Upload, X } from 'lucide-react';
import { api } from '../api';
import type { TableMetadata } from '../types';

export const CatalogueExplorer: React.FC = () => {
  const [tables, setTables] = useState<TableMetadata[]>([]);
  const [domains, setDomains] = useState<string[]>([]);
  const [domainFilter, setDomainFilter] = useState('');
  const [search, setSearch] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [preview, setPreview] = useState<{
    metadata: TableMetadata;
    columns: string[];
    total_rows: number;
    rows: Record<string, unknown>[];
  } | null>(null);
  const [showUpload, setShowUpload] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  // Upload form state
  const [upFile, setUpFile] = useState<File | null>(null);
  const [upTitle, setUpTitle] = useState('');
  const [upSource, setUpSource] = useState('Newsroom Custom Dataset');
  const [upUnits, setUpUnits] = useState('%');
  const [upDomain, setUpDomain] = useState('custom');
  const [upNotes, setUpNotes] = useState('');

  const loadList = async () => {
    const res = await api.listCatalogue({ domain: domainFilter || undefined, search: search || undefined });
    setTables(res.tables);
    setDomains(res.domains);
    if (!selectedId && res.tables.length > 0) {
      setSelectedId(res.tables[0].table_id);
    }
  };

  useEffect(() => {
    loadList();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [domainFilter, search]);

  useEffect(() => {
    if (selectedId) {
      api.previewTable(selectedId, 50).then(setPreview).catch(() => setPreview(null));
    }
  }, [selectedId]);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!upFile || !upTitle.trim()) return;
    const fd = new FormData();
    fd.append('file', upFile);
    fd.append('title', upTitle);
    fd.append('source', upSource);
    fd.append('units', upUnits);
    fd.append('domain', upDomain);
    fd.append('notes', upNotes);
    try {
      const resp = await api.uploadTable(fd);
      setUploadStatus(`Uploaded "${resp.table.title}" (${resp.table.row_count} rows). Ready for live fact-checking!`);
      setShowUpload(false);
      setUpFile(null);
      setUpTitle('');
      await loadList();
      setSelectedId(resp.table.table_id);
    } catch (err) {
      setUploadStatus(`Upload error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="space-y-6">
      <div className="editorial-card p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-indigo-700">
            Grounded Statistical Evidence
          </div>
          <h2 className="font-serif text-2xl font-bold text-slate-900">Official Data Catalogue</h2>
          <p className="text-sm text-slate-600 mt-0.5">
            OpenDOSM, Bank Negara Malaysia (BNM), World Bank, and IMF tables with bilingual metadata — plus custom CSV ingestion for your newsroom.
          </p>
        </div>
        <button
          onClick={() => setShowUpload((v) => !v)}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition"
        >
          <Plus className="w-4 h-4" />
          Upload Custom CSV Dataset
        </button>
      </div>

      {uploadStatus && (
        <div className="p-3.5 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 text-xs flex justify-between items-center">
          <span>{uploadStatus}</span>
          <button onClick={() => setUploadStatus(null)}>
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {showUpload && (
        <form onSubmit={handleUpload} className="editorial-card p-5 space-y-4 border-indigo-200 bg-indigo-50/20">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-sm text-slate-900 flex items-center gap-2">
              <Upload className="w-4 h-4 text-indigo-700" />
              Register Newsroom CSV into Metadata-Aware Retriever
            </h3>
            <button type="button" onClick={() => setShowUpload(false)}>
              <X className="w-4 h-4 text-slate-500" />
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <input
              required
              placeholder="Table Title (e.g. Penang Housing Price Index 2018-2025)"
              value={upTitle}
              onChange={(e) => setUpTitle(e.target.value)}
              className="px-3 py-2 rounded-lg border border-slate-300 bg-white"
            />
            <input
              placeholder="Source (e.g. NAPIC / OpenDOSM)"
              value={upSource}
              onChange={(e) => setUpSource(e.target.value)}
              className="px-3 py-2 rounded-lg border border-slate-300 bg-white"
            />
            <input
              placeholder="Units (e.g. %, RM, index)"
              value={upUnits}
              onChange={(e) => setUpUnits(e.target.value)}
              className="px-3 py-2 rounded-lg border border-slate-300 bg-white"
            />
            <input
              placeholder="Domain (e.g. housing, cpi, custom)"
              value={upDomain}
              onChange={(e) => setUpDomain(e.target.value)}
              className="px-3 py-2 rounded-lg border border-slate-300 bg-white"
            />
            <input
              placeholder="Notes / Base Year / Methodology"
              value={upNotes}
              onChange={(e) => setUpNotes(e.target.value)}
              className="px-3 py-2 rounded-lg border border-slate-300 bg-white md:col-span-2"
            />
          </div>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <input
              type="file"
              accept=".csv"
              required
              onChange={(e) => setUpFile(e.target.files?.[0] || null)}
              className="text-xs"
            />
            <button
              type="submit"
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold"
            >
              Ingest &amp; Index Table
            </button>
          </div>
        </form>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Table list */}
        <div className="lg:col-span-5 space-y-3">
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search EN/BM titles, tags, notes..."
                className="w-full pl-9 pr-3 py-2 text-xs rounded-lg border border-slate-300 bg-white"
              />
            </div>
            <select
              value={domainFilter}
              onChange={(e) => setDomainFilter(e.target.value)}
              className="px-3 py-2 text-xs rounded-lg border border-slate-300 bg-white"
            >
              <option value="">All Domains</option>
              {domains.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-2 max-h-[620px] overflow-y-auto pr-1">
            {tables.map((t) => (
              <button
                key={t.table_id}
                onClick={() => setSelectedId(t.table_id)}
                className={`w-full text-left p-3.5 rounded-xl border transition ${
                  selectedId === t.table_id
                    ? 'bg-indigo-50/70 border-indigo-300 shadow-sm'
                    : 'bg-white border-slate-200 hover:border-slate-300'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="font-semibold text-xs text-slate-900 leading-snug">{t.title}</div>
                  <span className="px-2 py-0.5 rounded bg-slate-100 text-[10px] font-mono text-slate-600 shrink-0">
                    {t.domain}
                  </span>
                </div>
                <div className="text-[11px] text-slate-500 mt-1 italic">{t.title_ms}</div>
                <div className="flex flex-wrap items-center gap-2 mt-2 text-[11px] text-slate-600 font-mono">
                  <span>{t.source.split('/')[0]}</span>
                  <span>·</span>
                  <span>
                    {t.period_start}–{t.period_end}
                  </span>
                  <span>·</span>
                  <span>{t.row_count} rows</span>
                  {t.base_year && <span className="text-amber-700 font-semibold">Base {t.base_year}=100</span>}
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Right: Table schema & data preview */}
        <div className="lg:col-span-7">
          {preview ? (
            <div className="editorial-card p-5 space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2 text-xs font-mono text-indigo-700">
                    <Database className="w-3.5 h-3.5" />
                    <span>{preview.metadata.table_id}</span>
                  </div>
                  <h3 className="font-serif text-xl font-bold text-slate-900 mt-0.5">{preview.metadata.title}</h3>
                  <p className="text-xs text-slate-500 italic">{preview.metadata.title_ms}</p>
                </div>
                {preview.metadata.source_url && (
                  <a
                    href={preview.metadata.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-700 hover:underline shrink-0"
                  >
                    Official Portal <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-[10px] uppercase text-slate-500">Units</div>
                  <div className="font-semibold text-slate-900 mt-0.5">{preview.metadata.units}</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-[10px] uppercase text-slate-500">Frequency</div>
                  <div className="font-semibold text-slate-900 mt-0.5 capitalize">{preview.metadata.frequency}</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-[10px] uppercase text-slate-500">Base Year</div>
                  <div className="font-semibold text-slate-900 mt-0.5 font-mono">
                    {preview.metadata.base_year || 'N/A'}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-[10px] uppercase text-slate-500">Coverage</div>
                  <div className="font-semibold text-slate-900 mt-0.5 font-mono">
                    {preview.metadata.period_start} → {preview.metadata.period_end}
                  </div>
                </div>
              </div>

              <div className="p-3 rounded-lg bg-amber-50/60 border border-amber-200/80 text-xs text-amber-950">
                <strong>Editorial &amp; Statistical Notes:</strong> {preview.metadata.notes}
              </div>

              <div>
                <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
                  <span className="font-semibold text-slate-700 flex items-center gap-1.5">
                    <FileSpreadsheet className="w-3.5 h-3.5" />
                    Preview ({preview.rows.length} of {preview.total_rows} rows)
                  </span>
                </div>
                <div className="overflow-x-auto max-h-96 border border-slate-200 rounded-lg">
                  <table className="min-w-full text-xs text-left">
                    <thead className="bg-slate-100 sticky top-0 text-slate-700 font-mono">
                      <tr>
                        {preview.columns.map((c) => (
                          <th key={c} className="px-3 py-2 border-b border-slate-200 whitespace-nowrap">
                            {c}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 tabular-nums">
                      {preview.rows.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-50">
                          {preview.columns.map((c) => (
                            <td key={c} className="px-3 py-1.5 whitespace-nowrap font-mono text-[11px] text-slate-800">
                              {row[c] != null ? String(row[c]) : '—'}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : (
            <div className="editorial-card p-10 text-center text-sm text-slate-500">
              Select an official table on the left to inspect its schema, metadata, and rows.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
