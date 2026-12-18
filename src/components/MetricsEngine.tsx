import React, { useEffect, useMemo, useState } from 'react';
import {
  Play,
  Plus,
  Trash2,
  CheckCircle2,
  AlertCircle,
  ShieldCheck,
  Code2,
  Layers,
  Loader2,
  Clock,
  Sliders,
  Sparkles,
  Copy,
  Check,
} from 'lucide-react';
import {
  ExecutionReport,
  MetricSummaryStats,
  RegisteredMetric,
  SampleInput,
  ValidationResponse,
  executeMetrics,
  registerMetric,
  unregisterMetric,
  validateMetricCode,
} from '../services/metricsApi';

interface MetricsEngineProps {
  metrics: RegisteredMetric[];
  onMetricsChange: (metrics: RegisteredMetric[]) => void;
  isLoading: boolean;
  loadError: string | null;
  externalSamples?: { samples: SampleInput[]; label: string; nonce: number } | null;
}

interface StarterTemplate {
  id: string;
  label: string;
  name: string;
  description: string;
  tags: string[];
  threshold: string;
  code: string;
}

const STARTER_TEMPLATES: StarterTemplate[] = [
  {
    id: 'function',
    label: 'def Function',
    name: 'faithfulness_blend',
    description: 'Balances BERTScore semantic alignment with unigram precision against reference.',
    tags: ['semantic', 'precision'],
    threshold: '0.65',
    code: `def custom_metric(output: str, reference: str) -> dict:
    """Return a float in [0, 1] or a dict containing 'score' plus diagnostics."""
    if not output or not reference:
        return {"score": 0.0, "bertscore": 0.0, "unigram_precision": 0.0}

    bert_f1 = calculate_bertscore(output, reference)["f1"]
    r1_prec = calculate_rouge(output, reference, rouge_type="rouge1")["precision"]
    score = round(0.6 * bert_f1 + 0.4 * r1_prec, 4)

    return {
        "score": score,
        "bertscore": bert_f1,
        "unigram_precision": r1_prec,
    }`,
  },
  {
    id: 'decorator',
    label: '@register_metric',
    name: 'json_validity_check',
    description: 'Verifies valid JSON output and checks overlap with expected reference keys.',
    tags: ['structured', 'json', 'gate'],
    threshold: '1.0',
    code: `import json

@register_metric("json_validity_check", description="Checks valid JSON output and schema keys")
def score_json(output: str, reference: str) -> dict:
    try:
        pred_obj = json.loads(output)
        ref_obj = json.loads(reference)
    except ValueError:
        return {"score": 0.0, "valid_json": False}

    if isinstance(pred_obj, dict) and isinstance(ref_obj, dict) and ref_obj:
        matched = set(pred_obj.keys()) & set(ref_obj.keys())
        ratio = round(len(matched) / len(ref_obj), 4)
        return {"score": ratio, "valid_json": True, "matched_keys": len(matched)}
    return {"score": 1.0, "valid_json": True}`,
  },
  {
    id: 'lambda',
    label: 'lambda',
    name: 'quick_f1_overlap',
    description: 'Compact lambda calculating token overlap F1 between output and reference.',
    tags: ['lambda', 'fast'],
    threshold: '0.5',
    code: `lambda output, reference: round(
    (2 * len(set(tokenize(output)) & set(tokenize(reference)))) /
    max(1, len(set(tokenize(output))) + len(set(tokenize(reference)))),
    4
)`,
  },
  {
    id: 'class',
    label: 'BaseMetric Class',
    name: 'jaccard_similarity',
    description: 'Class-based metric inheriting from BaseMetric.',
    tags: ['class', 'lexical'],
    threshold: '0.5',
    code: `class JaccardSimilarity(BaseMetric):
    description = "Set-level Jaccard similarity on normalized tokens."

    def score(self, output: str, reference: str, context=None) -> float:
        a = set(tokenize(output))
        b = set(tokenize(reference))
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return round(len(a & b) / len(a | b), 4)`,
  },
  {
    id: 'context',
    label: 'Context-Aware',
    name: 'required_facts_gate',
    description: 'Scores presence of required facts supplied via sample context JSON.',
    tags: ['context', 'factuality'],
    threshold: '0.8',
    code: `def custom_metric(output: str, reference: str, context: dict) -> dict:
    """Uses optional context={'required': [...]} per sample."""
    required = context.get("required") or []
    if not required:
        return {"score": calculate_rouge_f1(output, reference, "rougeL"), "mode": "rouge_fallback"}
    lower_out = output.lower()
    hits = [item for item in required if str(item).lower() in lower_out]
    return {
        "score": round(len(hits) / len(required), 4),
        "hits": hits,
        "missing": [item for item in required if item not in hits],
    }`,
  },
];

const DEFAULT_SAMPLES: SampleInput[] = [
  {
    id: 1,
    output: 'The quick brown fox leaps swiftly over the sleepy dog in the yard.',
    reference: 'The quick brown fox jumps gracefully over the lazy sleeping dog in the garden.',
    context: { required: ['fox', 'dog'] },
  },
  {
    id: 2,
    output: 'Paris is the capital city of France, known for the Eiffel Tower.',
    reference: 'The capital of France is Paris.',
    context: { required: ['Paris', 'France'] },
  },
  {
    id: 3,
    output: 'Quarterly revenue increased by 14 percent due to higher cloud adoption.',
    reference: 'Cloud adoption drove a 14% rise in quarterly revenue.',
    context: { required: ['revenue', '14', 'cloud'] },
  },
];

export function MetricsEngine({
  metrics,
  onMetricsChange,
  isLoading,
  loadError,
  externalSamples,
}: MetricsEngineProps) {
  const [filter, setFilter] = useState<'all' | 'custom' | 'builtin'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedMetricName, setSelectedMetricName] = useState<string | null>(null);
  const [checkedForRun, setCheckedForRun] = useState<string[]>([
    'bleu',
    'rougeL',
    'meteor',
    'bertscore',
    'semantic_lexical_hybrid',
  ]);

  // Editor state
  const [name, setName] = useState(STARTER_TEMPLATES[0].name);
  const [description, setDescription] = useState(STARTER_TEMPLATES[0].description);
  const [tagsInput, setTagsInput] = useState(STARTER_TEMPLATES[0].tags.join(', '));
  const [thresholdInput, setThresholdInput] = useState(STARTER_TEMPLATES[0].threshold);
  const [code, setCode] = useState(STARTER_TEMPLATES[0].code);
  const [copied, setCopied] = useState(false);

  // Validation & registration feedback
  const [validation, setValidation] = useState<ValidationResponse | null>(null);
  const [isValidating, setIsValidating] = useState(false);
  const [isRegistering, setIsRegistering] = useState(false);
  const [actionMessage, setActionMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  // Batch execution state
  const [samples, setSamples] = useState<SampleInput[]>(DEFAULT_SAMPLES);
  const [samplesSourceLabel, setSamplesSourceLabel] = useState<string | null>(null);
  const [includeDraftCode, setIncludeDraftCode] = useState(true);
  const [isExecuting, setIsExecuting] = useState(false);
  const [executionReport, setExecutionReport] = useState<ExecutionReport | null>(null);
  const [executionError, setExecutionError] = useState<string | null>(null);

  useEffect(() => {
    if (externalSamples && externalSamples.samples.length > 0) {
      setSamples(externalSamples.samples);
      setSamplesSourceLabel(externalSamples.label);
      setExecutionReport(null);
      setExecutionError(null);
    }
  }, [externalSamples?.nonce]);

  const selectedMetric = useMemo(
    () => metrics.find((m) => m.name === selectedMetricName) || null,
    [metrics, selectedMetricName]
  );

  const filteredMetrics = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return metrics.filter((m) => {
      if (filter === 'builtin' && !m.is_builtin) return false;
      if (filter === 'custom' && m.is_builtin) return false;
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q) ||
        m.tags.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [metrics, filter, searchQuery]);

  const toggleRunMetric = (metricName: string) => {
    setCheckedForRun((prev) =>
      prev.includes(metricName) ? prev.filter((m) => m !== metricName) : [...prev, metricName]
    );
  };

  const handleLoadMetric = (m: RegisteredMetric) => {
    setSelectedMetricName(m.name);
    setActionMessage(null);
    setValidation(null);
    if (!m.is_builtin && m.code) {
      setName(m.name);
      setDescription(m.description || '');
      setTagsInput((m.tags || []).join(', '));
      setThresholdInput(m.threshold !== null && m.threshold !== undefined ? String(m.threshold) : '');
      setCode(m.code);
    }
  };

  const handleApplyTemplate = (tpl: StarterTemplate) => {
    setSelectedMetricName(null);
    setName(tpl.name);
    setDescription(tpl.description);
    setTagsInput(tpl.tags.join(', '));
    setThresholdInput(tpl.threshold);
    setCode(tpl.code);
    setValidation(null);
    setActionMessage(null);
  };

  const handleValidate = async () => {
    setIsValidating(true);
    setActionMessage(null);
    try {
      const res = await validateMetricCode(code);
      setValidation(res);
    } catch (err) {
      setValidation({
        ok: false,
        valid: false,
        errors: [err instanceof Error ? err.message : 'Validation request failed.'],
      });
    } finally {
      setIsValidating(false);
    }
  };

  const handleRegister = async () => {
    setIsRegistering(true);
    setActionMessage(null);
    try {
      const tags = tagsInput
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean);
      const parsedThreshold = thresholdInput.trim() === '' ? null : Number(thresholdInput);
      const threshold =
        parsedThreshold !== null && Number.isFinite(parsedThreshold)
          ? Math.max(0, Math.min(1, parsedThreshold))
          : null;

      const { metric, metrics: updated } = await registerMetric({
        name: name.trim(),
        code,
        description: description.trim(),
        tags,
        threshold,
      });
      onMetricsChange(updated);
      setSelectedMetricName(metric.name);
      if (!checkedForRun.includes(metric.name)) {
        setCheckedForRun((prev) => [...prev, metric.name]);
      }
      setValidation({ ok: true, valid: true, errors: [], warnings: [] });
      setActionMessage({ type: 'success', text: `Registered '${metric.name}' in Python engine.` });
    } catch (err) {
      setActionMessage({
        type: 'error',
        text: err instanceof Error ? err.message : 'Registration failed.',
      });
    } finally {
      setIsRegistering(false);
    }
  };

  const handleDelete = async (metricName: string) => {
    setActionMessage(null);
    try {
      const updated = await unregisterMetric(metricName);
      onMetricsChange(updated);
      setCheckedForRun((prev) => prev.filter((m) => m !== metricName));
      if (selectedMetricName === metricName) {
        setSelectedMetricName(null);
      }
      setActionMessage({ type: 'success', text: `Removed '${metricName}' from registry.` });
    } catch (err) {
      setActionMessage({
        type: 'error',
        text: err instanceof Error ? err.message : 'Failed to unregister metric.',
      });
    }
  };

  const handleExecute = async () => {
    setIsExecuting(true);
    setExecutionError(null);
    try {
      const parsedThreshold = thresholdInput.trim() === '' ? null : Number(thresholdInput);
      const validMetrics = checkedForRun.filter((m) => metrics.some((reg) => reg.name === m));
      const report = await executeMetrics({
        samples: samples.filter((s) => s.output.trim() || s.reference.trim()),
        metrics: validMetrics,
        inline_metric:
          includeDraftCode && code.trim()
            ? {
                name: name.trim() || 'inline_draft',
                code,
                description: description.trim(),
                threshold:
                  parsedThreshold !== null && Number.isFinite(parsedThreshold)
                    ? Math.max(0, Math.min(1, parsedThreshold))
                    : null,
              }
            : undefined,
      });
      setExecutionReport(report);
    } catch (err) {
      setExecutionError(err instanceof Error ? err.message : 'Execution failed.');
    } finally {
      setIsExecuting(false);
    }
  };

  const updateSample = (idx: number, field: 'output' | 'reference', value: string) => {
    setSamples((prev) => prev.map((s, i) => (i === idx ? { ...s, [field]: value } : s)));
  };

  const addSample = () => {
    setSamples((prev) => [
      ...prev,
      { id: Date.now(), output: '', reference: '' },
    ]);
  };

  const removeSample = (idx: number) => {
    if (samples.length <= 1) return;
    setSamples((prev) => prev.filter((_, i) => i !== idx));
  };

  const copyCode = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const customCount = metrics.filter((m) => !m.is_builtin).length;
  const builtinCount = metrics.filter((m) => m.is_builtin).length;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">
            Modular Python Runtime &bull; eval_core
          </div>
          <h1 className="text-lg font-bold text-white tracking-tight">Custom Metrics Engine</h1>
        </div>
        <div className="flex items-center gap-3 text-[11px] font-mono">
          <span className="px-2.5 py-1 rounded bg-[#16191F] border border-gray-800 text-gray-400">
            Built-in: <strong className="text-white">{builtinCount}</strong>
          </span>
          <span className="px-2.5 py-1 rounded bg-blue-500/10 border border-blue-500/30 text-blue-400">
            Custom: <strong className="text-white">{customCount}</strong>
          </span>
        </div>
      </div>

      {loadError && (
        <div className="p-3 rounded border border-red-500/40 bg-red-500/10 text-red-300 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{loadError}</span>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Metric Registry */}
        <div className="xl:col-span-4 bg-[#0F1116] border border-gray-800 rounded overflow-hidden flex flex-col">
          <div className="px-4 py-3 border-b border-gray-800 bg-[#16191F] flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase">
              <Layers className="w-4 h-4 text-blue-400" />
              Metric Registry
            </div>
            <button
              onClick={() => handleApplyTemplate(STARTER_TEMPLATES[0])}
              className="text-[10px] font-bold uppercase text-blue-400 hover:text-blue-300 flex items-center gap-1"
            >
              <Plus className="w-3 h-3" /> New
            </button>
          </div>

          <div className="p-3 border-b border-gray-800 space-y-2">
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search metrics or tags..."
              className="w-full px-2.5 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs text-gray-300 font-mono outline-none focus:border-blue-500"
            />
            <div className="flex bg-[#0A0B0E] p-0.5 rounded border border-gray-800">
              {(['all', 'custom', 'builtin'] as const).map((tab) => (
                <button
                  key={tab}
                  onClick={() => setFilter(tab)}
                  className={`flex-1 py-1 text-[10px] font-bold uppercase rounded transition-colors ${
                    filter === tab ? 'bg-gray-800 text-white' : 'text-gray-500 hover:text-gray-300'
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
          </div>

          <div className="divide-y divide-gray-800/70 max-h-[540px] overflow-y-auto">
            {isLoading ? (
              <div className="p-6 text-center text-xs text-gray-500 flex items-center justify-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
                Loading Python registry...
              </div>
            ) : filteredMetrics.length === 0 ? (
              <div className="p-6 text-center text-xs text-gray-600">No metrics match your filter.</div>
            ) : (
              filteredMetrics.map((m) => {
                const isSelected = selectedMetricName === m.name;
                const isChecked = checkedForRun.includes(m.name);
                return (
                  <div
                    key={m.name}
                    onClick={() => handleLoadMetric(m)}
                    className={`p-3 cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-500/10' : 'hover:bg-gray-800/30'
                    }`}
                  >
                    <div className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={isChecked}
                        onClick={(e) => e.stopPropagation()}
                        onChange={() => toggleRunMetric(m.name)}
                        title="Include in batch execution"
                        className="mt-1 w-3.5 h-3.5 rounded bg-[#0A0B0E] border-gray-700 text-blue-600 focus:ring-blue-500"
                      />
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center justify-between gap-2">
                          <span className={`text-xs font-mono font-bold truncate ${isSelected ? 'text-blue-400' : 'text-gray-200'}`}>
                            {m.name}
                          </span>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span
                              className={`text-[9px] font-mono px-1.5 py-0.5 rounded border ${
                                m.is_builtin
                                  ? 'bg-gray-800 text-gray-400 border-gray-700'
                                  : 'bg-blue-500/10 text-blue-400 border-blue-500/30'
                              }`}
                            >
                              {m.is_builtin ? 'built-in' : 'custom'}
                            </span>
                            {!m.is_builtin && (
                              <button
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleDelete(m.name);
                                }}
                                title={`Unregister ${m.name}`}
                                className="text-gray-600 hover:text-red-400 p-0.5"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>
                        </div>
                        <p className="text-[10px] text-gray-500 mt-1 line-clamp-2">{m.description || 'Custom Python metric'}</p>
                        <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
                          {m.threshold !== null && (
                            <span className="text-[9px] font-mono text-amber-400">≥ {m.threshold}</span>
                          )}
                          {m.tags.slice(0, 3).map((tag) => (
                            <span key={tag} className="text-[9px] font-mono text-gray-500">
                              #{tag}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right: Editor & Live Batch Runner */}
        <div className="xl:col-span-8 space-y-6">
          {/* Define & Register Panel */}
          <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
            <div className="px-4 py-3 border-b border-gray-800 bg-[#16191F] flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase">
                <Code2 className="w-4 h-4 text-blue-400" />
                Define &amp; Register Scoring Function
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {STARTER_TEMPLATES.map((tpl) => (
                  <button
                    key={tpl.id}
                    onClick={() => handleApplyTemplate(tpl)}
                    className="px-2 py-1 text-[10px] font-mono rounded bg-[#0A0B0E] border border-gray-800 text-gray-400 hover:text-white hover:border-gray-600 transition-colors"
                  >
                    {tpl.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-4 space-y-4">
              {selectedMetric?.is_builtin && (
                <div className="text-[11px] bg-[#16191F] border border-gray-800 rounded px-3 py-2 text-gray-400">
                  Viewing built-in metric <strong className="text-blue-400">{selectedMetric.name}</strong> ({selectedMetric.description}). Customize it below under a new name.
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div className="space-y-1">
                  <label className="text-[10px] font-bold text-gray-500 uppercase tracking-wider">Metric ID (snake_case)</label>
                  <input
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="my_custom_score"
                    className="w-full px-3 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[10px] font-bold text-gray-500 uppercase tracking-wider">Tags (comma-separated)</label>
                  <input
                    type="text"
                    value={tagsInput}
                    onChange={(e) => setTagsInput(e.target.value)}
                    placeholder="semantic, gate, hybrid"
                    className="w-full px-3 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[10px] font-bold text-gray-500 uppercase tracking-wider">Pass Threshold (0–1)</label>
                  <input
                    type="number"
                    min="0"
                    max="1"
                    step="0.05"
                    value={thresholdInput}
                    onChange={(e) => setThresholdInput(e.target.value)}
                    placeholder="Optional, e.g. 0.7"
                    className="w-full px-3 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs font-mono text-gray-200 outline-none focus:border-blue-500"
                  />
                </div>
              </div>

              <div className="space-y-1">
                <label className="text-[10px] font-bold text-gray-500 uppercase tracking-wider">Description</label>
                <input
                  type="text"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Describe what this custom scoring function measures"
                  className="w-full px-3 py-1.5 bg-[#0A0B0E] border border-gray-800 rounded text-xs text-gray-200 outline-none focus:border-blue-500"
                />
              </div>

              <div className="rounded border border-gray-700/80 overflow-hidden bg-[#0A0B0E]">
                <div className="flex items-center justify-between px-3 py-2 bg-[#16191F] border-b border-gray-800 text-[10px] font-mono">
                  <div className="flex items-center gap-2 text-gray-400">
                    <Sliders className="w-3.5 h-3.5 text-blue-400" />
                    <span>{name || 'custom_metric'}.py</span>
                  </div>
                  <div className="flex items-center gap-3">
                    <button onClick={copyCode} className="text-gray-400 hover:text-white flex items-center gap-1">
                      {copied ? <Check className="w-3 h-3 text-green-400" /> : <Copy className="w-3 h-3" />}
                      {copied ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                </div>
                <textarea
                  value={code}
                  onChange={(e) => {
                    setCode(e.target.value);
                    setValidation(null);
                  }}
                  spellCheck={false}
                  className="w-full h-56 bg-transparent text-xs font-mono text-gray-200 p-4 outline-none resize-y leading-relaxed"
                />
              </div>

              {validation && (
                <div
                  className={`p-3 rounded border text-xs ${
                    validation.valid
                      ? 'bg-green-500/10 border-green-500/30 text-green-300'
                      : 'bg-red-500/10 border-red-500/30 text-red-300'
                  }`}
                >
                  <div className="flex items-center gap-2 font-bold">
                    {validation.valid ? <ShieldCheck className="w-4 h-4" /> : <AlertCircle className="w-4 h-4" />}
                    <span>
                      {validation.valid
                        ? `Syntax & AST safety checks passed (${validation.node_count ?? 0} nodes)`
                        : 'Validation failed'}
                    </span>
                  </div>
                  {validation.errors && validation.errors.length > 0 && (
                    <ul className="mt-1.5 list-disc list-inside space-y-0.5 font-mono text-[11px]">
                      {validation.errors.map((err, i) => (
                        <li key={i}>{err}</li>
                      ))}
                    </ul>
                  )}
                  {validation.warnings && validation.warnings.length > 0 && (
                    <ul className="mt-1.5 list-disc list-inside space-y-0.5 text-amber-300 text-[11px]">
                      {validation.warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  )}
                </div>
              )}

              {actionMessage && (
                <div
                  className={`p-2.5 rounded border text-xs flex items-center gap-2 ${
                    actionMessage.type === 'success'
                      ? 'bg-green-500/10 border-green-500/30 text-green-300'
                      : 'bg-red-500/10 border-red-500/30 text-red-300'
                  }`}
                >
                  {actionMessage.type === 'success' ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0" />
                  ) : (
                    <AlertCircle className="w-4 h-4 shrink-0" />
                  )}
                  <span>{actionMessage.text}</span>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <span className="text-[10px] text-gray-500 font-mono">
                  Isolated Python AST sandbox &bull; pure computation imports only
                </span>
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleValidate}
                    disabled={isValidating}
                    className="px-3 py-1.5 rounded border border-gray-700 text-[11px] font-bold uppercase text-gray-300 hover:bg-gray-800 hover:text-white transition-colors flex items-center gap-1.5 disabled:opacity-50"
                  >
                    {isValidating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ShieldCheck className="w-3.5 h-3.5" />}
                    Validate AST
                  </button>
                  <button
                    onClick={handleRegister}
                    disabled={isRegistering || !name.trim() || !code.trim()}
                    className="px-4 py-1.5 rounded bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold uppercase transition-colors flex items-center gap-1.5 disabled:opacity-50"
                  >
                    {isRegistering ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                    Register Metric
                  </button>
                </div>
              </div>
            </div>
          </div>

          {/* Batch Execution Console */}
          <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
            <div className="px-4 py-3 border-b border-gray-800 bg-[#16191F] flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase">
                <Play className="w-4 h-4 text-green-400" />
                Live Batch Executor ({samples.length} samples &bull; {checkedForRun.length + (includeDraftCode ? 1 : 0)} metrics)
              </div>
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1.5 text-[10px] font-mono text-gray-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeDraftCode}
                    onChange={(e) => setIncludeDraftCode(e.target.checked)}
                    className="w-3.5 h-3.5 rounded bg-[#0A0B0E] border-gray-700 text-blue-600"
                  />
                  Run editor draft
                </label>
                <button
                  onClick={addSample}
                  className="text-[10px] font-bold uppercase text-blue-400 hover:text-blue-300 flex items-center gap-1"
                >
                  <Plus className="w-3 h-3" /> Add Sample
                </button>
                <button
                  onClick={handleExecute}
                  disabled={isExecuting}
                  className="px-3.5 py-1.5 rounded bg-green-600 hover:bg-green-700 text-white text-[11px] font-bold uppercase transition-colors flex items-center gap-1.5 disabled:opacity-50"
                >
                  {isExecuting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3 h-3 fill-current" />}
                  Run Python Engine
                </button>
              </div>
            </div>

            <div className="p-4 space-y-4">
              {samplesSourceLabel && (
                <div className="px-3 py-2 rounded border border-blue-500/30 bg-blue-500/10 text-[11px] font-mono text-blue-300 flex items-center justify-between gap-2">
                  <span>Loaded live rows from: <strong>{samplesSourceLabel}</strong></span>
                  <button
                    onClick={() => {
                      setSamples(DEFAULT_SAMPLES);
                      setSamplesSourceLabel(null);
                    }}
                    className="text-[10px] uppercase text-blue-400 hover:text-white"
                  >
                    Reset
                  </button>
                </div>
              )}
              <div className="space-y-2.5">
                {samples.map((sample, idx) => (
                  <div key={sample.id ?? idx} className="grid grid-cols-1 md:grid-cols-12 gap-2 items-start bg-[#0A0B0E] border border-gray-800 rounded p-2.5">
                    <div className="md:col-span-5 space-y-1">
                      <label className="text-[9px] font-mono text-gray-500 uppercase">Sample #{idx + 1} Output</label>
                      <textarea
                        rows={2}
                        value={sample.output}
                        onChange={(e) => updateSample(idx, 'output', e.target.value)}
                        className="w-full bg-[#0F1116] border border-gray-800 rounded p-2 text-[11px] font-mono text-gray-200 outline-none focus:border-blue-500 resize-none"
                      />
                    </div>
                    <div className="md:col-span-6 space-y-1">
                      <label className="text-[9px] font-mono text-gray-500 uppercase">Reference Text</label>
                      <textarea
                        rows={2}
                        value={sample.reference}
                        onChange={(e) => updateSample(idx, 'reference', e.target.value)}
                        className="w-full bg-[#0F1116] border border-gray-800 rounded p-2 text-[11px] font-mono text-gray-200 outline-none focus:border-blue-500 resize-none"
                      />
                    </div>
                    <div className="md:col-span-1 flex md:justify-end md:pt-5">
                      <button
                        onClick={() => removeSample(idx)}
                        disabled={samples.length <= 1}
                        className="text-gray-600 hover:text-red-400 disabled:opacity-30 p-1"
                        title="Remove sample"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              {executionError && (
                <div className="p-3 rounded border border-red-500/40 bg-red-500/10 text-red-300 text-xs flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{executionError}</span>
                </div>
              )}

              {executionReport && (
                <div className="space-y-4 pt-2 border-t border-gray-800">
                  <div className="flex items-center justify-between text-[10px] font-mono text-gray-400">
                    <span className="text-green-400 font-bold uppercase">Execution Complete</span>
                    <span className="flex items-center gap-1">
                      <Clock className="w-3 h-3" /> Total Python runtime: {executionReport.total_latency_ms.toFixed(2)} ms
                    </span>
                  </div>

                  {/* Summary Cards */}
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2.5">
                    {(Object.entries(executionReport.summary) as Array<[string, MetricSummaryStats]>).map(([metricName, stats]) => (
                      <div key={metricName} className="bg-[#0A0B0E] border border-gray-800 rounded p-3">
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-[10px] font-mono font-bold text-blue-400 truncate" title={metricName}>
                            {metricName}
                          </span>
                          <span className="text-[9px] font-mono text-gray-500">{stats.avg_latency_ms}ms</span>
                        </div>
                        <div className="text-xl font-mono font-bold text-white mt-1">
                          {(stats.mean * 100).toFixed(1)}%
                        </div>
                        <div className="text-[9px] font-mono text-gray-500 mt-1 flex items-center justify-between">
                          <span>min {(stats.min * 100).toFixed(0)} / max {(stats.max * 100).toFixed(0)}</span>
                          {stats.error_count > 0 && <span className="text-red-400">{stats.error_count} err</span>}
                        </div>
                        {stats.pass_rate !== null && (
                          <div className="mt-1.5 text-[9px] font-mono text-amber-400">
                            Pass rate: {(stats.pass_rate * 100).toFixed(0)}% (≥ {stats.threshold})
                          </div>
                        )}
                      </div>
                    ))}
                  </div>

                  {/* Per-Sample Score Matrix */}
                  <div className="overflow-x-auto border border-gray-800 rounded">
                    <table className="w-full text-left border-collapse min-w-[600px]">
                      <thead className="bg-[#16191F] text-[10px] font-bold text-gray-500 uppercase">
                        <tr>
                          <th className="px-3 py-2 border-b border-gray-800 w-16">#</th>
                          <th className="px-3 py-2 border-b border-gray-800 w-56">Output</th>
                          {Object.keys(executionReport.summary).map((mName) => (
                            <th key={mName} className="px-3 py-2 border-b border-gray-800 font-mono">
                              {mName}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="text-[11px] font-mono divide-y divide-gray-800/70">
                        {executionReport.samples.map((row, rIdx) => (
                          <tr key={row.id} className="hover:bg-gray-800/20 align-top">
                            <td className="px-3 py-2 text-gray-500">{rIdx + 1}</td>
                            <td className="px-3 py-2 text-gray-300 font-sans text-[11px] max-w-[220px] truncate" title={row.output}>
                              {row.output}
                            </td>
                            {Object.keys(executionReport.summary).map((mName) => {
                              const cell = row.scores[mName];
                              if (!cell) return <td key={mName} className="px-3 py-2 text-gray-600">—</td>;
                              if (cell.error) {
                                return (
                                  <td key={mName} className="px-3 py-2 text-red-400" title={cell.error}>
                                    ERR
                                  </td>
                                );
                              }
                              const detailSummary =
                                cell.details && Object.keys(cell.details).length > 0
                                  ? Object.entries(cell.details)
                                      .map(([k, v]) => {
                                        if (Array.isArray(v)) return `${k}: ${v.join(', ')}`;
                                        if (v && typeof v === 'object') {
                                          return `${k}: ${Object.entries(v as Record<string, unknown>)
                                            .map(([sk, sv]) => `${sk}=${String(sv)}`)
                                            .join(', ')}`;
                                        }
                                        return `${k}: ${String(v)}`;
                                      })
                                      .join(' | ')
                                  : '';
                              return (
                                <td key={mName} className="px-3 py-2" title={detailSummary}>
                                  <span
                                    className={
                                      cell.passed === false
                                        ? 'text-red-400'
                                        : cell.passed === true
                                        ? 'text-green-400'
                                        : cell.score >= 0.75
                                        ? 'text-green-400'
                                        : cell.score >= 0.5
                                        ? 'text-blue-400'
                                        : 'text-amber-400'
                                    }
                                  >
                                    {(cell.score * 100).toFixed(1)}%
                                  </span>
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
