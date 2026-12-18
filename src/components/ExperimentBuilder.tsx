import React, { useEffect, useState, useMemo } from 'react';
import { Play, Search, UploadCloud, FileText, CheckCircle2, AlertCircle, Plus, X, ListPlus, Loader2, Trash2 } from 'lucide-react';
import { Experiment } from '../types';
import { RegisteredMetric } from '../services/metricsApi';

interface ExperimentBuilderProps {
  onRunBatch?: (exps: Partial<Experiment>[]) => void;
  registeredMetrics?: RegisteredMetric[];
  initialDataset?: string | null;
}

const COLORS = ['#3b82f6', '#22c55e', '#a855f7', '#f59e0b', '#ec4899', '#ef4444', '#06b6d4'];

export function ExperimentBuilder({ onRunBatch, registeredMetrics = [], initialDataset }: ExperimentBuilderProps) {
  const [name, setName] = useState('');
  const [datasetSource, setDatasetSource] = useState<'hf' | 'local'>('hf');
  const [dataset, setDataset] = useState(initialDataset || 'HuggingFaceH4/instruction-dataset');

  useEffect(() => {
    if (initialDataset) {
      setDatasetSource('hf');
      setDataset(initialDataset);
    }
  }, [initialDataset]);
  const [localFile, setLocalFile] = useState<File | null>(null);
  const [csvColumns, setCsvColumns] = useState<string[]>([]);
  const [csvError, setCsvError] = useState<string>('');
  
  const [models, setModels] = useState<string[]>([
    'meta-llama/Meta-Llama-3-8B-Instruct',
    'mistralai/Mistral-7B-Instruct-v0.2'
  ]);
  
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>(['accuracy']);
  const [queue, setQueue] = useState<Partial<Experiment>[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingIndex, setProcessingIndex] = useState(-1);

  const metricsList = useMemo(() => {
    const baseMetrics = [
      { id: 'accuracy', name: 'Accuracy', tag: 'Standard', desc: 'Exact match or semantic categorical accuracy' },
      { id: 'bleu', name: 'BLEU (1-4)', tag: 'Advanced NLP', desc: 'Modified n-gram precision with brevity penalty for generated text' },
      { id: 'rouge', name: 'ROUGE (L/1/2)', tag: 'Advanced NLP', desc: 'Recall-oriented longest common subsequence & n-gram overlap' },
      { id: 'meteor', name: 'METEOR', tag: 'Advanced NLP', desc: 'Harmonic mean of precision/recall with stemming and chunk penalty' },
      { id: 'bertscore', name: 'BERTScore', tag: 'Embedding AI', desc: 'Contextual token embedding cosine similarity & semantic match' },
      { id: 'relevance', name: 'Relevance', tag: 'Heuristic', desc: 'Contextual relevance of response to prompt' },
      { id: 'fluency', name: 'Fluency', tag: 'Linguistic', desc: 'Grammar, sentence structure, and readability' },
      { id: 'custom', name: 'Custom AI Grader', tag: 'User-Defined', desc: 'Injected Python evaluation function or custom rubric' },
    ];
    const baseIds = new Set(baseMetrics.map((m) => m.id));
    const customEntries = registeredMetrics
      .filter((m) => !m.is_builtin && !baseIds.has(m.name))
      .map((m) => ({
        id: m.name,
        name: m.name,
        tag: 'Custom Python',
        desc: m.description || 'Registered Python scoring function',
      }));
    return [...baseMetrics, ...customEntries];
  }, [registeredMetrics]);

  const handleToggleMetric = (id: string) => {
    setSelectedMetrics(prev => 
      prev.includes(id) ? prev.filter(m => m !== id) : [...prev, id]
    );
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.name.endsWith('.csv')) {
      setCsvError('Please upload a valid CSV file.');
      setLocalFile(null);
      setCsvColumns([]);
      return;
    }
    setLocalFile(file);
    setCsvError('');

    const reader = new FileReader();
    reader.onload = (event) => {
      const text = event.target?.result as string;
      const firstLine = text.split('\n')[0];
      const columns = firstLine.split(',').map(c => c.trim().replace(/^"|"$/g, ''));
      setCsvColumns(columns);

      if (!columns.includes('prompt')) {
        setCsvError("Warning: Missing 'prompt' column. Evaluation may fail.");
      }
    };
    reader.readAsText(file);
  };

  const updateModel = (idx: number, value: string) => {
    const newModels = [...models];
    newModels[idx] = value;
    setModels(newModels);
  };

  const removeModel = (idx: number) => {
    setModels(models.filter((_, i) => i !== idx));
  };

  const addModel = () => {
    if (models.length < 7) {
      setModels([...models, '']);
    }
  };

  const getCurrentConfig = (): Partial<Experiment> => {
    const datasetName = datasetSource === 'hf' ? dataset : `local://${localFile?.name || 'uploaded.csv'}`;
    const validModels = models.filter(m => m.trim().length > 0);
    return {
      name: name || 'Untitled Experiment',
      dataset: datasetName,
      models: validModels,
      metrics: selectedMetrics as any[],
      status: 'running'
    };
  };

  const handleAddToQueue = () => {
    setQueue([...queue, getCurrentConfig()]);
    // Reset basic fields for next item
    setName('');
  };

  const handleRunQueue = async () => {
    if (!onRunBatch) return;
    setIsProcessing(true);
    
    // Simulate processing each item sequentially
    for (let i = 0; i < queue.length; i++) {
      setProcessingIndex(i);
      await new Promise(resolve => setTimeout(resolve, 1500));
    }
    
    onRunBatch(queue);
    setQueue([]);
    setIsProcessing(false);
    setProcessingIndex(-1);
  };

  const hasValidModels = models.filter(m => m.trim().length > 0).length >= 2;
  const isRunnable = name && (datasetSource === 'hf' ? dataset : localFile) && hasValidModels && selectedMetrics.length > 0;

  return (
    <div className="space-y-6">
      {/* Queue Section */}
      {queue.length > 0 && (
        <div className="bg-[#16191F] rounded border border-blue-500/50 overflow-hidden">
          <div className="px-4 py-3 border-b border-gray-800 bg-[#0F1116] flex items-center justify-between">
            <div className="text-xs font-bold text-blue-400 uppercase flex items-center gap-2">
              <ListPlus className="w-4 h-4" />
              Evaluation Queue ({queue.length})
            </div>
            {isProcessing && (
              <div className="text-[10px] text-gray-400 font-mono">
                Processing {processingIndex + 1} of {queue.length}...
              </div>
            )}
          </div>
          <div className="p-4 space-y-2">
            {queue.map((item, idx) => (
              <div key={idx} className={`flex items-center justify-between p-3 rounded border ${isProcessing && idx === processingIndex ? 'bg-blue-500/10 border-blue-500/50' : 'bg-[#0A0B0E] border-gray-800'}`}>
                <div className="flex items-center gap-4">
                  <div className="w-5 h-5 shrink-0 flex items-center justify-center">
                    {isProcessing && idx === processingIndex ? (
                      <Loader2 className="w-4 h-4 text-blue-500 animate-spin" />
                    ) : isProcessing && idx < processingIndex ? (
                      <CheckCircle2 className="w-4 h-4 text-green-500" />
                    ) : (
                      <div className="w-1.5 h-1.5 rounded-full bg-gray-600"></div>
                    )}
                  </div>
                  <div>
                    <h4 className="text-xs font-bold text-gray-300">{item.name}</h4>
                    <p className="text-[10px] text-gray-500 font-mono mt-0.5">{item.dataset} • {item.models?.length} models</p>
                  </div>
                </div>
                {!isProcessing && (
                  <button onClick={() => setQueue(queue.filter((_, i) => i !== idx))} className="text-gray-600 hover:text-red-400 p-1">
                    <Trash2 className="w-4 h-4" />
                  </button>
                )}
              </div>
            ))}
          </div>
          <div className="px-4 py-3 bg-[#0F1116] border-t border-gray-800 flex justify-between items-center">
            {isProcessing ? (
              <div className="w-full bg-gray-800 rounded-full h-1.5">
                <div className="bg-blue-500 h-1.5 rounded-full transition-all duration-300" style={{ width: `${((processingIndex) / queue.length) * 100}%` }}></div>
              </div>
            ) : (
              <>
                <button onClick={() => setQueue([])} className="text-[10px] font-bold text-gray-500 hover:text-red-400 uppercase">Clear Queue</button>
                <button 
                  onClick={handleRunQueue}
                  className="px-4 py-1.5 rounded bg-blue-600 text-[11px] font-bold text-white hover:bg-blue-700 transition-all flex items-center gap-2 uppercase tracking-wider"
                >
                  <Play className="w-3 h-3 fill-current" />
                  Run All Experiments
                </button>
              </>
            )}
          </div>
        </div>
      )}

      <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">New Experiment Configuration</div>

      <div className={`bg-[#16191F] p-6 rounded border border-gray-800 space-y-6 ${isProcessing ? 'opacity-50 pointer-events-none' : ''}`}>
        
        {/* Basic Info */}
        <div className="space-y-2">
          <label className="block text-[10px] font-bold text-gray-500 uppercase tracking-widest">Experiment Name</label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g., Multi-Model Code Gen Evaluation"
            className="w-full px-3 py-2 bg-[#0F1116] border border-gray-800 rounded text-sm text-gray-300 focus:ring-1 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all font-mono"
          />
        </div>

        <div className="h-px bg-gray-800" />

        {/* Dataset Selection */}
        <div className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <label className="block text-[10px] font-bold text-gray-500 uppercase tracking-widest">Dataset Source</label>
            <div className="flex bg-gray-900 rounded p-0.5 border border-gray-800 w-fit">
              <button 
                onClick={() => setDatasetSource('hf')}
                className={`px-3 py-1 text-[10px] font-bold uppercase rounded transition-colors ${datasetSource === 'hf' ? 'bg-gray-800 text-white' : 'text-gray-500 hover:text-gray-300'}`}
              >
                Hugging Face
              </button>
              <button 
                onClick={() => setDatasetSource('local')}
                className={`px-3 py-1 text-[10px] font-bold uppercase rounded transition-colors ${datasetSource === 'local' ? 'bg-gray-800 text-white' : 'text-gray-500 hover:text-gray-300'}`}
              >
                Local CSV
              </button>
            </div>
          </div>

          {datasetSource === 'hf' ? (
            <div className="space-y-2">
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                  <Search className="h-4 w-4 text-gray-600" />
                </div>
                <input
                  type="text"
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                  placeholder="username/dataset-name"
                  className="w-full pl-9 pr-3 py-2 bg-[#0F1116] border border-gray-800 rounded text-sm text-gray-300 focus:ring-1 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all font-mono"
                />
              </div>
              <p className="text-[10px] text-gray-600 font-mono">Will pull test split from Hugging Face Datasets API automatically.</p>
            </div>
          ) : (
            <div className="space-y-2">
              <div className="border border-dashed border-gray-700 bg-[#0F1116] rounded flex flex-col items-center justify-center p-6 text-center hover:border-gray-500 transition-colors relative">
                <input type="file" accept=".csv" onChange={handleFileUpload} className="absolute inset-0 w-full h-full opacity-0 cursor-pointer" />
                <UploadCloud className="w-5 h-5 text-gray-500 mb-2" />
                <p className="text-xs text-gray-400">Click or drag CSV to upload</p>
                <p className="text-[10px] text-gray-600 mt-1">Requires 'prompt' column</p>
              </div>
              {localFile && (
                <div className="flex items-center justify-between p-2 bg-gray-900 border border-gray-800 rounded mt-2">
                  <div className="flex items-center gap-2">
                    <FileText className="w-4 h-4 text-blue-500" />
                    <span className="text-xs text-gray-300 font-mono">{localFile.name}</span>
                  </div>
                  {csvError ? (
                    <AlertCircle className="w-4 h-4 text-amber-500" title={csvError} />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-green-500" />
                  )}
                </div>
              )}
              {csvColumns.length > 0 && (
                <div className="text-[10px] text-gray-500 font-mono flex flex-wrap gap-1 mt-2">
                  <span className="py-0.5">Detected columns:</span>
                  {csvColumns.map(c => <span key={c} className="px-1.5 py-0.5 bg-gray-800 rounded">{c}</span>)}
                </div>
              )}
              {csvError && <p className="text-[10px] text-amber-500 mt-1">{csvError}</p>}
            </div>
          )}
        </div>

        <div className="h-px bg-gray-800" />

        {/* Models Setup */}
        <div className="space-y-4">
          <label className="block text-[10px] font-bold text-gray-500 uppercase tracking-widest flex items-center justify-between">
            <span>Models to Compare</span>
            <span className="text-gray-600 font-mono font-normal">Min 2</span>
          </label>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {models.map((model, idx) => (
              <div key={idx} className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-sm shrink-0" style={{ backgroundColor: COLORS[idx % COLORS.length] }} />
                <div className="relative flex-1">
                  <input
                    type="text"
                    value={model}
                    onChange={(e) => updateModel(idx, e.target.value)}
                    placeholder="Hugging Face Model ID"
                    className="w-full px-3 py-2 bg-[#0F1116] border border-gray-800 rounded text-sm text-gray-300 focus:ring-1 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all font-mono"
                  />
                  {models.length > 2 && (
                    <button
                      onClick={() => removeModel(idx)}
                      className="absolute right-2 top-1/2 -translate-y-1/2 text-gray-600 hover:text-red-400 p-1 bg-[#0F1116]"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
          {models.length < 7 && (
            <button
              onClick={addModel}
              className="text-[10px] text-blue-500 hover:text-blue-400 font-bold uppercase tracking-wider flex items-center gap-1 mt-2"
            >
              <Plus className="w-3 h-3" /> Add Model
            </button>
          )}
        </div>

        <div className="h-px bg-gray-800" />

        {/* Metrics */}
        <div className="space-y-2">
          <label className="block text-[10px] font-bold text-gray-500 uppercase tracking-widest">Evaluation Metrics</label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {metricsList.map(metric => {
              const isSelected = selectedMetrics.includes(metric.id);
              return (
                <div 
                  key={metric.id}
                  onClick={() => handleToggleMetric(metric.id)}
                  className={`p-3 rounded border cursor-pointer transition-all flex items-start gap-3 ${
                    isSelected 
                      ? 'border-blue-500 bg-blue-500/5' 
                      : 'border-gray-800 bg-[#0F1116] hover:border-gray-700 hover:bg-gray-800/50'
                  }`}
                >
                  <div className={`mt-0.5 w-4 h-4 rounded-sm border flex items-center justify-center shrink-0 ${
                    isSelected ? 'bg-blue-600 border-blue-600' : 'border-gray-700 bg-gray-900'
                  }`}>
                    {isSelected && <svg className="w-3 h-3 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M5 13l4 4L19 7" /></svg>}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <h4 className={`text-xs font-bold ${isSelected ? 'text-blue-400' : 'text-gray-300'}`}>
                        {metric.name}
                      </h4>
                      {metric.tag && (
                        <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-gray-800 text-gray-400 border border-gray-700">
                          {metric.tag}
                        </span>
                      )}
                    </div>
                    <p className={`text-[10px] font-mono mt-1 ${isSelected ? 'text-blue-500/80' : 'text-gray-500'}`}>
                      {metric.desc}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="pt-4 flex flex-col-reverse sm:flex-row justify-end gap-3">
          <button 
            onClick={handleAddToQueue}
            disabled={!isRunnable}
            className="w-full sm:w-auto px-4 py-1.5 rounded border border-gray-700 text-[11px] font-bold text-gray-400 hover:bg-gray-800 hover:text-white transition-all uppercase flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <ListPlus className="w-3 h-3" />
            Add to Queue
          </button>
          <button 
            onClick={() => onRunBatch?.([getCurrentConfig()])}
            disabled={!isRunnable}
            className="w-full sm:w-auto justify-center px-4 py-1.5 rounded bg-blue-600 text-[11px] font-bold text-white hover:bg-blue-700 transition-all flex items-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed uppercase tracking-wider"
          >
            <Play className="w-3 h-3 fill-current" />
            Run Single Evaluation
          </button>
        </div>

      </div>
    </div>
  );
}
