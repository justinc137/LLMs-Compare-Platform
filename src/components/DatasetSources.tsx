import React, { useEffect, useState } from 'react';
import {
  Search,
  Database,
  Bookmark,
  BookmarkCheck,
  Loader2,
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  Code2,
  Trash2,
  Download,
  Heart,
} from 'lucide-react';
import {
  HFDatasetSummary,
  HFRowsResponse,
  HFSplitOption,
  fetchHFRows,
  fetchHFSplits,
  removeSavedDataset,
  saveDataset,
  searchHFDatasets,
} from '../services/datasetsApi';
import { SampleInput } from '../services/metricsApi';

interface DatasetSourcesProps {
  savedDatasets: HFDatasetSummary[];
  onSavedDatasetsChange: (datasets: HFDatasetSummary[]) => void;
  initialDatasetId?: string | null;
  onUseInExperiment?: (datasetId: string) => void;
  onSendToMetricsEngine?: (samples: SampleInput[], datasetLabel: string) => void;
}

const QUICK_SEARCHES = ['squad_v2', 'truthful_qa', 'gsm8k', 'mmlu', 'humaneval', 'cnn_dailymail'];
const PAGE_SIZE = 8;

function formatCount(n: number): string {
  if (!n) return '0';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

export function DatasetSources({
  savedDatasets,
  onSavedDatasetsChange,
  initialDatasetId,
  onUseInExperiment,
  onSendToMetricsEngine,
}: DatasetSourcesProps) {
  const [query, setQuery] = useState('');
  const [searchResults, setSearchResults] = useState<HFDatasetSummary[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  const [selectedDataset, setSelectedDataset] = useState<HFDatasetSummary | null>(
    savedDatasets[0] || null
  );
  const [splits, setSplits] = useState<HFSplitOption[]>([]);
  const [selectedConfig, setSelectedConfig] = useState('');
  const [selectedSplit, setSelectedSplit] = useState('');
  const [offset, setOffset] = useState(0);
  const [rowsData, setRowsData] = useState<HFRowsResponse | null>(null);
  const [isLoadingSplits, setIsLoadingSplits] = useState(false);
  const [isLoadingRows, setIsLoadingRows] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [outputCol, setOutputCol] = useState('');
  const [refCol, setRefCol] = useState('');

  // Respond to sidebar click selection
  useEffect(() => {
    if (!initialDatasetId) return;
    const match =
      savedDatasets.find((d) => d.id === initialDatasetId) ||
      searchResults.find((d) => d.id === initialDatasetId) || {
        id: initialDatasetId,
        description: '',
        downloads: 0,
        likes: 0,
        tags: [],
      };
    setSelectedDataset(match);
  }, [initialDatasetId]);

  // Select first saved dataset if none selected yet
  useEffect(() => {
    if (!selectedDataset && savedDatasets.length > 0) {
      setSelectedDataset(savedDatasets[0]);
    }
  }, [savedDatasets, selectedDataset]);

  // Load splits whenever selectedDataset changes
  useEffect(() => {
    if (!selectedDataset?.id) return;
    let active = true;
    setIsLoadingSplits(true);
    setPreviewError(null);
    setSplits([]);
    setRowsData(null);
    setOffset(0);

    fetchHFSplits(selectedDataset.id)
      .then((list) => {
        if (!active) return;
        setSplits(list);
        if (list.length === 0) {
          setSelectedConfig('');
          setSelectedSplit('');
          setPreviewError('No previewable splits found for this dataset on Hugging Face Datasets Server.');
          return;
        }
        const preferred =
          list.find((s) => s.config === selectedDataset.config && s.split === selectedDataset.split) ||
          list.find((s) => s.split === 'validation') ||
          list.find((s) => s.split === 'test') ||
          list[0];
        setSelectedConfig(preferred.config);
        setSelectedSplit(preferred.split);
      })
      .catch((err) => {
        if (active) {
          setPreviewError(err instanceof Error ? err.message : 'Failed to load dataset splits.');
        }
      })
      .finally(() => {
        if (active) setIsLoadingSplits(false);
      });

    return () => {
      active = false;
    };
  }, [selectedDataset?.id]);

  // Load rows when dataset/config/split/offset change
  useEffect(() => {
    if (!selectedDataset?.id || !selectedConfig || !selectedSplit) return;
    let active = true;
    setIsLoadingRows(true);
    setPreviewError(null);

    fetchHFRows(selectedDataset.id, selectedConfig, selectedSplit, offset, PAGE_SIZE)
      .then((data) => {
        if (!active) return;
        setRowsData(data);
        setOutputCol((prev) => (prev && data.features.includes(prev) ? prev : data.suggested_prompt_col));
        setRefCol((prev) => (prev && data.features.includes(prev) ? prev : data.suggested_ref_col));
      })
      .catch((err) => {
        if (active) {
          setPreviewError(err instanceof Error ? err.message : 'Failed to fetch dataset rows.');
        }
      })
      .finally(() => {
        if (active) setIsLoadingRows(false);
      });

    return () => {
      active = false;
    };
  }, [selectedDataset?.id, selectedConfig, selectedSplit, offset]);

  const handleSearch = async (overrideQuery?: string) => {
    const q = (overrideQuery !== undefined ? overrideQuery : query).trim();
    if (overrideQuery !== undefined) setQuery(overrideQuery);
    setIsSearching(true);
    setSearchError(null);
    setHasSearched(true);
    try {
      const results = await searchHFDatasets(q, 10);
      setSearchResults(results);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Search failed.');
    } finally {
      setIsSearching(false);
    }
  };

  const isSaved = (id: string) => savedDatasets.some((d) => d.id === id);

  const handleToggleSave = async (ds: HFDatasetSummary) => {
    try {
      if (isSaved(ds.id)) {
        const updated = await removeSavedDataset(ds.id);
        onSavedDatasetsChange(updated);
      } else {
        const payload: HFDatasetSummary = {
          ...ds,
          config: selectedDataset?.id === ds.id ? selectedConfig : ds.config,
          split: selectedDataset?.id === ds.id ? selectedSplit : ds.split,
          num_rows: selectedDataset?.id === ds.id && rowsData ? rowsData.num_rows_total : ds.num_rows,
        };
        const updated = await saveDataset(payload);
        onSavedDatasetsChange(updated);
      }
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : 'Unable to update saved datasets.');
    }
  };

  const handleSendToEngine = () => {
    if (!rowsData || !onSendToMetricsEngine) return;
    const mapped: SampleInput[] = rowsData.rows.map((r) => ({
      id: r.row_idx + 1,
      output: r.data[outputCol] || '',
      reference: r.data[refCol] || '',
    }));
    onSendToMetricsEngine(mapped, `${rowsData.dataset} (${rowsData.config}/${rowsData.split})`);
  };

  const uniqueConfigs = Array.from(new Set(splits.map((s) => s.config)));
  const splitsForConfig = splits.filter((s) => s.config === selectedConfig).map((s) => s.split);

  const displayList = hasSearched ? searchResults : savedDatasets;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">
            Live Hugging Face Hub &amp; Datasets Server
          </div>
          <h1 className="text-lg font-bold text-white tracking-tight">HF Datasets Explorer</h1>
        </div>
        <div className="text-[11px] font-mono px-2.5 py-1 rounded bg-[#16191F] border border-gray-800 text-gray-400">
          Pinned: <strong className="text-white">{savedDatasets.length}</strong>
        </div>
      </div>

      {/* Live Search Bar */}
      <div className="bg-[#0F1116] border border-gray-800 rounded p-4 space-y-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSearch();
          }}
          className="flex flex-col sm:flex-row gap-2"
        >
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-gray-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search Hugging Face datasets (e.g., squad_v2, truthful_qa, gsm8k)..."
              className="w-full pl-9 pr-3 py-2 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500"
            />
          </div>
          <button
            type="submit"
            disabled={isSearching}
            className="px-4 py-2 rounded bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold uppercase transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
          >
            {isSearching ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
            Search Hub
          </button>
          {hasSearched && (
            <button
              type="button"
              onClick={() => {
                setHasSearched(false);
                setQuery('');
                setSearchError(null);
              }}
              className="px-3 py-2 rounded border border-gray-700 text-gray-400 hover:text-white text-[11px] font-bold uppercase"
            >
              Show Saved
            </button>
          )}
        </form>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] font-mono text-gray-500 mr-1">Quick search:</span>
          {QUICK_SEARCHES.map((term) => (
            <button
              key={term}
              onClick={() => handleSearch(term)}
              className="px-2 py-0.5 rounded bg-[#0A0B0E] border border-gray-800 hover:border-blue-500/50 text-[10px] font-mono text-gray-400 hover:text-blue-400 transition-colors"
            >
              {term}
            </button>
          ))}
        </div>

        {searchError && (
          <div className="p-2.5 rounded border border-red-500/40 bg-red-500/10 text-red-300 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{searchError}</span>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Dataset List (Saved or Search Results) */}
        <div className="xl:col-span-4 bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
          <div className="px-4 py-3 border-b border-gray-800 bg-[#16191F] flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase">
              <Database className="w-4 h-4 text-blue-400" />
              {hasSearched ? `Search Results (${searchResults.length})` : `Saved Datasets (${savedDatasets.length})`}
            </div>
          </div>

          <div className="divide-y divide-gray-800/70 max-h-[560px] overflow-y-auto">
            {isSearching ? (
              <div className="p-6 text-center text-xs text-gray-500 flex items-center justify-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
                Searching Hugging Face Hub...
              </div>
            ) : displayList.length === 0 ? (
              <div className="p-6 text-center text-xs text-gray-600">
                {hasSearched ? 'No matching datasets found.' : 'No saved datasets yet. Search above to pin one.'}
              </div>
            ) : (
              displayList.map((ds) => {
                const isSelected = selectedDataset?.id === ds.id;
                const saved = isSaved(ds.id);
                return (
                  <div
                    key={ds.id}
                    onClick={() => setSelectedDataset(ds)}
                    className={`p-3.5 cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-500/10' : 'hover:bg-gray-800/30'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span
                        className={`text-xs font-mono font-bold truncate ${
                          isSelected ? 'text-blue-400' : 'text-gray-200'
                        }`}
                        title={ds.id}
                      >
                        {ds.id}
                      </span>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleToggleSave(ds);
                        }}
                        title={saved ? 'Remove from saved' : 'Save dataset'}
                        className={`shrink-0 p-1 rounded transition-colors ${
                          saved ? 'text-blue-400 hover:text-red-400' : 'text-gray-500 hover:text-blue-400'
                        }`}
                      >
                        {saved ? (
                          hasSearched ? <BookmarkCheck className="w-3.5 h-3.5" /> : <Trash2 className="w-3.5 h-3.5" />
                        ) : (
                          <Bookmark className="w-3.5 h-3.5" />
                        )}
                      </button>
                    </div>
                    {ds.description && (
                      <p className="text-[10px] text-gray-500 mt-1 line-clamp-2">{ds.description}</p>
                    )}
                    <div className="flex flex-wrap items-center gap-3 mt-2 text-[10px] font-mono text-gray-500">
                      {ds.downloads > 0 && (
                        <span className="flex items-center gap-1">
                          <Download className="w-3 h-3" /> {formatCount(ds.downloads)}
                        </span>
                      )}
                      {ds.likes > 0 && (
                        <span className="flex items-center gap-1">
                          <Heart className="w-3 h-3" /> {formatCount(ds.likes)}
                        </span>
                      )}
                      {ds.num_rows && ds.num_rows > 0 && (
                        <span>{formatCount(ds.num_rows)} rows</span>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right: Live Split & Row Preview */}
        <div className="xl:col-span-8 bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
          {!selectedDataset ? (
            <div className="p-10 text-center text-xs text-gray-500">
              Select or search for a Hugging Face dataset to preview live rows.
            </div>
          ) : (
            <>
              <div className="px-4 py-3 border-b border-gray-800 bg-[#16191F] flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs font-mono font-bold text-white truncate">{selectedDataset.id}</div>
                  {rowsData && (
                    <div className="text-[10px] font-mono text-gray-500 mt-0.5">
                      {rowsData.num_rows_total.toLocaleString()} total rows &bull; {rowsData.features.length} columns
                    </div>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    onClick={() => handleToggleSave(selectedDataset)}
                    className={`px-2.5 py-1.5 rounded border text-[10px] font-bold uppercase flex items-center gap-1.5 transition-colors ${
                      isSaved(selectedDataset.id)
                        ? 'border-blue-500/40 bg-blue-500/10 text-blue-400'
                        : 'border-gray-700 text-gray-300 hover:bg-gray-800'
                    }`}
                  >
                    {isSaved(selectedDataset.id) ? (
                      <>
                        <BookmarkCheck className="w-3.5 h-3.5" /> Saved
                      </>
                    ) : (
                      <>
                        <Bookmark className="w-3.5 h-3.5" /> Save
                      </>
                    )}
                  </button>
                  {onUseInExperiment && (
                    <button
                      onClick={() => onUseInExperiment(selectedDataset.id)}
                      className="px-2.5 py-1.5 rounded border border-gray-700 text-gray-200 hover:bg-gray-800 text-[10px] font-bold uppercase flex items-center gap-1.5"
                    >
                      <FlaskConical className="w-3.5 h-3.5 text-blue-400" /> Use in Experiment
                    </button>
                  )}
                  {onSendToMetricsEngine && rowsData && rowsData.rows.length > 0 && (
                    <button
                      onClick={handleSendToEngine}
                      className="px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-700 text-white text-[10px] font-bold uppercase flex items-center gap-1.5"
                    >
                      <Code2 className="w-3.5 h-3.5" /> Score in Metrics Engine
                    </button>
                  )}
                </div>
              </div>

              <div className="p-4 space-y-4">
                {/* Split Controls & Column Mapping */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                  <div className="space-y-1">
                    <label className="text-[9px] font-bold text-gray-500 uppercase tracking-wider">Config</label>
                    <select
                      value={selectedConfig}
                      disabled={isLoadingSplits || uniqueConfigs.length === 0}
                      onChange={(e) => {
                        const nextCfg = e.target.value;
                        setSelectedConfig(nextCfg);
                        const firstSplit = splits.find((s) => s.config === nextCfg);
                        if (firstSplit) setSelectedSplit(firstSplit.split);
                        setOffset(0);
                      }}
                      className="w-full px-2.5 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500 disabled:opacity-50"
                    >
                      {uniqueConfigs.length === 0 ? (
                        <option value="">—</option>
                      ) : (
                        uniqueConfigs.map((cfg) => (
                          <option key={cfg} value={cfg}>{cfg}</option>
                        ))
                      )}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-[9px] font-bold text-gray-500 uppercase tracking-wider">Split</label>
                    <select
                      value={selectedSplit}
                      disabled={isLoadingSplits || splitsForConfig.length === 0}
                      onChange={(e) => {
                        setSelectedSplit(e.target.value);
                        setOffset(0);
                      }}
                      className="w-full px-2.5 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500 disabled:opacity-50"
                    >
                      {splitsForConfig.length === 0 ? (
                        <option value="">—</option>
                      ) : (
                        splitsForConfig.map((sp) => (
                          <option key={sp} value={sp}>{sp}</option>
                        ))
                      )}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-[9px] font-bold text-gray-500 uppercase tracking-wider">Output / Input Col</label>
                    <select
                      value={outputCol}
                      disabled={!rowsData || rowsData.features.length === 0}
                      onChange={(e) => setOutputCol(e.target.value)}
                      className="w-full px-2.5 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500 disabled:opacity-50"
                    >
                      {(rowsData?.features || []).map((f) => (
                        <option key={f} value={f}>{f}</option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-[9px] font-bold text-gray-500 uppercase tracking-wider">Reference Col</label>
                    <select
                      value={refCol}
                      disabled={!rowsData || rowsData.features.length === 0}
                      onChange={(e) => setRefCol(e.target.value)}
                      className="w-full px-2.5 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500 disabled:opacity-50"
                    >
                      {(rowsData?.features || []).map((f) => (
                        <option key={f} value={f}>{f}</option>
                      ))}
                    </select>
                  </div>
                </div>

                {previewError && (
                  <div className="p-3 rounded border border-amber-500/40 bg-amber-500/10 text-amber-300 text-xs flex items-center gap-2">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    <span>{previewError}</span>
                  </div>
                )}

                {isLoadingSplits || isLoadingRows ? (
                  <div className="p-10 text-center text-xs text-gray-500 flex items-center justify-center gap-2 border border-gray-800 rounded bg-[#0A0B0E]">
                    <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
                    Fetching live rows from Hugging Face...
                  </div>
                ) : rowsData && rowsData.rows.length > 0 ? (
                  <>
                    <div className="overflow-x-auto border border-gray-800 rounded">
                      <table className="w-full text-left border-collapse min-w-[680px]">
                        <thead className="bg-[#16191F] text-[10px] text-gray-500 uppercase font-bold">
                          <tr>
                            <th className="px-3 py-2 border-b border-gray-800 w-14">Row</th>
                            {rowsData.features.slice(0, 5).map((col) => (
                              <th key={col} className="px-3 py-2 border-b border-gray-800 font-mono">
                                {col}
                                {col === outputCol && <span className="ml-1 text-[9px] text-blue-400">(out)</span>}
                                {col === refCol && <span className="ml-1 text-[9px] text-green-400">(ref)</span>}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="text-[11px] divide-y divide-gray-800/70">
                          {rowsData.rows.map((row) => (
                            <tr key={row.row_idx} className="hover:bg-gray-800/20 align-top">
                              <td className="px-3 py-2 font-mono text-gray-500">{row.row_idx}</td>
                              {rowsData.features.slice(0, 5).map((col) => (
                                <td key={col} className="px-3 py-2 text-gray-300 max-w-[260px]">
                                  <div className="line-clamp-3 break-words" title={row.data[col] || ''}>
                                    {row.data[col] || <span className="text-gray-600">—</span>}
                                  </div>
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="flex items-center justify-between text-[11px] font-mono text-gray-400">
                      <span>
                        Showing {rowsData.offset + 1}–{Math.min(rowsData.offset + rowsData.rows.length, rowsData.num_rows_total)} of {rowsData.num_rows_total.toLocaleString()}
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                          disabled={offset === 0}
                          className="px-2.5 py-1 rounded border border-gray-800 hover:bg-gray-800 disabled:opacity-40 flex items-center gap-1"
                        >
                          <ChevronLeft className="w-3.5 h-3.5" /> Prev
                        </button>
                        <button
                          onClick={() => setOffset(offset + PAGE_SIZE)}
                          disabled={offset + PAGE_SIZE >= rowsData.num_rows_total}
                          className="px-2.5 py-1 rounded border border-gray-800 hover:bg-gray-800 disabled:opacity-40 flex items-center gap-1"
                        >
                          Next <ChevronRight className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  </>
                ) : null}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
