import React, { useState, useMemo } from 'react';
import { Key, Save, Shield, Code2, Sparkles, Play, CheckCircle2, Sliders, Layers, HelpCircle } from 'lucide-react';
import { calculateBleu, calculateRouge, calculateMeteor, calculateBertScore } from '../utils/metrics';

interface PresetTemplate {
  id: string;
  name: string;
  badge: string;
  description: string;
  code: string;
}

const PRESET_TEMPLATES: PresetTemplate[] = [
  {
    id: 'hybrid',
    name: 'Semantic & Lexical Hybrid',
    badge: 'Recommended',
    description: 'Blends BERTScore (semantic) with METEOR and ROUGE-L (structural/recall).',
    code: `from eval_core.metrics import calculate_bleu, calculate_rouge, calculate_meteor, calculate_bertscore

def custom_metric(output: str, reference: str) -> float:
    """
    Balanced NLP composite metric:
    - 40% BERTScore (token-level contextual semantic equivalence)
    - 30% METEOR (recall-oriented with stem matching and chunk penalty)
    - 30% ROUGE-L (longest common subsequence fluency)
    """
    if not output or not reference:
        return 0.0

    bert_f1 = calculate_bertscore(output, reference)["f1"]
    meteor = calculate_meteor(output, reference, alpha=0.9, beta=3.0)
    rouge_l = calculate_rouge(output, reference, rouge_type="rougeL")["f1"]

    score = 0.40 * bert_f1 + 0.30 * meteor + 0.30 * rouge_l
    return round(float(score), 4)`
  },
  {
    id: 'precision_bleu',
    name: 'Precision-Guarded BLEU-4',
    badge: 'Translation & Strict',
    description: 'Enforces high precision on 1-4 grams combined with ROUGE-L recall.',
    code: `from eval_core.metrics import calculate_bleu, calculate_rouge

def custom_metric(output: str, reference: str) -> float:
    """
    High-precision translation and generation evaluator.
    Combines BLEU-4 brevity-penalized precision with ROUGE-L recall.
    """
    if not output or not reference:
        return 0.0

    bleu = calculate_bleu(output, reference, max_n=4, smooth=True)
    rouge_l = calculate_rouge(output, reference, rouge_type="rougeL")["f1"]

    # Geometric balance between BLEU precision and ROUGE recall
    score = (bleu * 0.6) + (rouge_l * 0.4)
    return round(float(score), 4)`
  },
  {
    id: 'meteor_grounded',
    name: 'METEOR Groundedness',
    badge: 'Recall & Factuality',
    description: 'Heavily penalizes hallucination gaps using METEOR recall and chunk penalty.',
    code: `from eval_core.metrics import calculate_meteor, calculate_bertscore

def custom_metric(output: str, reference: str) -> float:
    """
    Evaluates factual grounding in references.
    Applies strict chunk-fragmentation penalty to detect hallucinated fragments.
    """
    if not output or not reference:
        return 0.0

    # High beta increases penalty for scattered unlinked chunks
    meteor = calculate_meteor(output, reference, alpha=0.95, beta=3.5, gamma=0.6)
    bert_recall = calculate_bertscore(output, reference)["recall"]

    return round(0.65 * meteor + 0.35 * bert_recall, 4)`
  },
  {
    id: 'bertscore_semantic',
    name: 'BERTScore Semantic Match',
    badge: 'Contextual AI',
    description: 'Focuses purely on deep contextual token embeddings similarity.',
    code: `from eval_core.metrics import calculate_bertscore

def custom_metric(output: str, reference: str) -> float:
    """
    Deep semantic similarity using BERTScore token embeddings.
    Tolerates paraphrasing while demanding strong semantic fidelity.
    """
    if not output or not reference:
        return 0.0

    res = calculate_bertscore(output, reference, model_type="bert-base-uncased")
    return round(float(res["f1"]), 4)`
  },
  {
    id: 'simple_ratio',
    name: 'Length-Constrained Ratio',
    badge: 'Baseline',
    description: 'Minimalist length and token overlap baseline check.',
    code: `def custom_metric(output: str, reference: str) -> float:
    """
    Simple token overlap and length ratio match.
    """
    if not output or not reference:
        return 0.0
    out_tokens = set(output.lower().split())
    ref_tokens = set(reference.lower().split())
    if not ref_tokens:
        return 0.0
    overlap = len(out_tokens.intersection(ref_tokens)) / len(ref_tokens)
    len_ratio = min(len(output), len(reference)) / max(len(output), len(reference))
    return round(0.7 * overlap + 0.3 * len_ratio, 4)`
  }
];

export function Settings() {
  const [hfToken, setHfToken] = useState('hf_xxxxxxxxxxxxxxxxxxxx');
  const [openaiToken, setOpenaiToken] = useState('');
  const [saved, setSaved] = useState(false);
  const [activeTemplateId, setActiveTemplateId] = useState('hybrid');
  const [customMetricCode, setCustomMetricCode] = useState(PRESET_TEMPLATES[0].code);

  // Playground / Sandbox state
  const [testOutput, setTestOutput] = useState(
    'The quick brown fox leaps swiftly over the sleepy dog in the yard.'
  );
  const [testReference, setTestReference] = useState(
    'The quick brown fox jumps gracefully over the lazy sleeping dog in the garden.'
  );
  const [activeRougeTab, setActiveRougeTab] = useState<'rougeL' | 'rouge1' | 'rouge2'>('rougeL');

  const handleSelectTemplate = (template: PresetTemplate) => {
    setActiveTemplateId(template.id);
    setCustomMetricCode(template.code);
  };

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  // Live calculation of metrics in sandbox
  const liveResults = useMemo(() => {
    const bleu = calculateBleu(testOutput, testReference);
    const rouge = calculateRouge(testOutput, testReference);
    const meteor = calculateMeteor(testOutput, testReference);
    const bert = calculateBertScore(testOutput, testReference);

    // Calculate custom score simulated from active template or custom formula
    let customScore = 0;
    if (activeTemplateId === 'hybrid') {
      customScore = 0.4 * bert.f1 + 0.3 * meteor.score + 0.3 * rouge.rougeL.f1;
    } else if (activeTemplateId === 'precision_bleu') {
      customScore = 0.6 * bleu.score + 0.4 * rouge.rougeL.f1;
    } else if (activeTemplateId === 'meteor_grounded') {
      customScore = 0.65 * meteor.score + 0.35 * bert.recall;
    } else if (activeTemplateId === 'bertscore_semantic') {
      customScore = bert.f1;
    } else {
      // Length ratio fallback
      const outToks = new Set(testOutput.toLowerCase().split(/\s+/));
      const refToks = new Set(testReference.toLowerCase().split(/\s+/));
      const overlap = refToks.size > 0 ? Array.from(outToks).filter(t => refToks.has(t)).length / refToks.size : 0;
      const lenRatio = Math.max(testOutput.length, testReference.length) > 0 
        ? Math.min(testOutput.length, testReference.length) / Math.max(testOutput.length, testReference.length)
        : 0;
      customScore = 0.7 * overlap + 0.3 * lenRatio;
    }

    return {
      bleu,
      rouge,
      meteor,
      bert,
      customScore: Number(customScore.toFixed(4)),
    };
  }, [testOutput, testReference, activeTemplateId]);

  return (
    <div className="space-y-6 max-w-5xl">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">Evaluation Configuration</div>
          <h1 className="text-lg font-bold text-white tracking-tight">Metrics & Framework Settings</h1>
        </div>
        <div className="flex items-center gap-2">
          <button 
            onClick={handleSave}
            className="flex items-center gap-2 px-4 py-1.5 rounded bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold uppercase transition-colors"
          >
            {saved ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-green-300" />
                <span>Configuration Saved</span>
              </>
            ) : (
              <>
                <Save className="w-3.5 h-3.5" />
                <span>Save Configuration</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Custom Python Metric Engine */}
      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-6 py-4 border-b border-gray-800 bg-[#16191F] flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded bg-blue-500/10 border border-blue-500/30 flex items-center justify-center">
              <Code2 className="w-4 h-4 text-blue-400" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-gray-200">Custom Evaluation Metric Engine</h2>
              <p className="text-[10px] text-gray-500">Inject Python functions with access to native BLEU, ROUGE, METEOR, and BERTScore routines.</p>
            </div>
          </div>
          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-900/30 text-blue-400 border border-blue-500/30">
            Python 3.10+ / Eval-Core
          </span>
        </div>

        <div className="p-6 space-y-5">
          {/* Preset Selector */}
          <div>
            <label className="text-[10px] font-bold text-gray-400 uppercase tracking-widest block mb-2">
              Preset Metric Templates
            </label>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
              {PRESET_TEMPLATES.map((tpl) => {
                const isSelected = activeTemplateId === tpl.id;
                return (
                  <button
                    key={tpl.id}
                    onClick={() => handleSelectTemplate(tpl)}
                    className={`text-left p-2.5 rounded border transition-all ${
                      isSelected
                        ? 'border-blue-500 bg-blue-500/10 text-white'
                        : 'border-gray-800 bg-[#0A0B0E] text-gray-400 hover:border-gray-700 hover:bg-gray-900'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className={`text-xs font-bold ${isSelected ? 'text-blue-400' : 'text-gray-300'}`}>
                        {tpl.name}
                      </span>
                      <span className="text-[9px] font-mono px-1 py-0.2 rounded bg-gray-800 text-gray-400">
                        {tpl.badge}
                      </span>
                    </div>
                    <p className="text-[10px] text-gray-500 line-clamp-2 leading-relaxed">
                      {tpl.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Code Editor */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs text-gray-400">
              <span className="font-mono text-[11px] text-gray-500 flex items-center gap-1.5">
                <Sliders className="w-3.5 h-3.5 text-blue-500" />
                eval_metrics.py &bull; custom_metric(output: str, reference: str) -&gt; float
              </span>
              <span className="text-[10px] text-gray-500">Must return a normalized float in range [0.0, 1.0]</span>
            </div>

            <div className="rounded border border-gray-700/80 overflow-hidden bg-[#0A0B0E] font-mono text-xs">
              <div className="flex bg-[#16191F] text-gray-400 text-[11px] px-4 py-2 border-b border-gray-800 justify-between items-center">
                <div className="flex items-center gap-2">
                  <span className="w-2.5 h-2.5 rounded-full bg-red-500/40 inline-block"></span>
                  <span className="w-2.5 h-2.5 rounded-full bg-yellow-500/40 inline-block"></span>
                  <span className="w-2.5 h-2.5 rounded-full bg-green-500/40 inline-block"></span>
                  <span className="ml-2 text-gray-400 font-sans font-semibold text-[10px] uppercase">metric_function.py</span>
                </div>
                <span className="text-[10px] text-blue-400 font-mono">Available: calculate_bleu, calculate_rouge, calculate_meteor, calculate_bertscore</span>
              </div>
              <textarea 
                value={customMetricCode}
                onChange={(e) => {
                  setCustomMetricCode(e.target.value);
                  setActiveTemplateId('custom_edited');
                }}
                className="w-full h-56 bg-transparent text-gray-200 p-4 outline-none resize-y leading-relaxed font-mono"
                spellCheck={false}
              />
            </div>
          </div>

          {/* Available API quick cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
            <div className="bg-[#12141A] border border-gray-800/80 p-2.5 rounded">
              <div className="text-[10px] font-bold text-blue-400 font-mono">calculate_bleu(...)</div>
              <div className="text-[9px] text-gray-500 mt-1">n-gram precision (1-4) with brevity penalty.</div>
            </div>
            <div className="bg-[#12141A] border border-gray-800/80 p-2.5 rounded">
              <div className="text-[10px] font-bold text-green-400 font-mono">calculate_rouge(...)</div>
              <div className="text-[9px] text-gray-500 mt-1">ROUGE-1, ROUGE-2, and ROUGE-L LCS overlap.</div>
            </div>
            <div className="bg-[#12141A] border border-gray-800/80 p-2.5 rounded">
              <div className="text-[10px] font-bold text-purple-400 font-mono">calculate_meteor(...)</div>
              <div className="text-[9px] text-gray-500 mt-1">Weighted harmonic mean with chunk penalty.</div>
            </div>
            <div className="bg-[#12141A] border border-gray-800/80 p-2.5 rounded">
              <div className="text-[10px] font-bold text-amber-400 font-mono">calculate_bertscore(...)</div>
              <div className="text-[9px] text-gray-500 mt-1">Deep contextual embedding cosine alignment.</div>
            </div>
          </div>
        </div>
      </div>

      {/* Live Metric Playground / Interactive Sandbox */}
      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-6 py-4 border-b border-gray-800 bg-[#16191F] flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded bg-purple-500/10 border border-purple-500/30 flex items-center justify-center">
              <Sparkles className="w-4 h-4 text-purple-400" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-gray-200">Live Metric Test Bench &amp; Inspector</h2>
              <p className="text-[10px] text-gray-500">Test outputs against references to view real-time calculations across all advanced metrics.</p>
            </div>
          </div>
          <div className="flex gap-1.5">
            <button 
              onClick={() => {
                setTestOutput('The quick brown fox leaps swiftly over the sleepy dog.');
                setTestReference('The quick brown fox jumps gracefully over the lazy sleeping dog.');
              }}
              className="text-[9px] font-mono px-2 py-1 bg-gray-800 text-gray-300 hover:text-white rounded border border-gray-700"
            >
              Paraphrase
            </button>
            <button 
              onClick={() => {
                setTestOutput('Photosynthesis converts solar energy into chemical energy stored in glucose.');
                setTestReference('Plants use sunlight to synthesize nutrients from carbon dioxide and water via photosynthesis.');
              }}
              className="text-[9px] font-mono px-2 py-1 bg-gray-800 text-gray-300 hover:text-white rounded border border-gray-700"
            >
              Summary
            </button>
          </div>
        </div>

        <div className="p-6 space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label className="text-[10px] font-bold text-gray-400 uppercase tracking-widest flex items-center justify-between">
                <span>Model Output (Candidate)</span>
                <span className="text-gray-600 font-mono text-[9px]">{testOutput.split(/\s+/).filter(Boolean).length} tokens</span>
              </label>
              <textarea 
                value={testOutput}
                onChange={(e) => setTestOutput(e.target.value)}
                rows={3}
                className="w-full bg-[#0A0B0E] border border-gray-800 focus:border-blue-500 rounded p-3 text-xs text-gray-200 font-mono outline-none"
                placeholder="Enter model generated candidate text..."
              />
            </div>
            <div className="space-y-1.5">
              <label className="text-[10px] font-bold text-gray-400 uppercase tracking-widest flex items-center justify-between">
                <span>Reference Text (Ground Truth)</span>
                <span className="text-gray-600 font-mono text-[9px]">{testReference.split(/\s+/).filter(Boolean).length} tokens</span>
              </label>
              <textarea 
                value={testReference}
                onChange={(e) => setTestReference(e.target.value)}
                rows={3}
                className="w-full bg-[#0A0B0E] border border-gray-800 focus:border-blue-500 rounded p-3 text-xs text-gray-200 font-mono outline-none"
                placeholder="Enter gold standard reference text..."
              />
            </div>
          </div>

          {/* Live Metrics Result Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 pt-2">
            {/* Custom Metric Score Card */}
            <div className="bg-[#141824] border border-blue-500/40 rounded p-3 relative overflow-hidden flex flex-col justify-between">
              <div className="absolute top-0 right-0 w-16 h-16 bg-blue-500/5 rounded-bl-full pointer-events-none" />
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-blue-400 uppercase tracking-wider">Custom Metric</span>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300 font-mono">Injected</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.customScore * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-400 mt-0.5 font-mono">
                  Score: {liveResults.customScore}
                </p>
              </div>
              <div className="mt-3 pt-2 border-t border-gray-800/80 text-[9px] text-gray-400">
                Formula: {activeTemplateId}
              </div>
            </div>

            {/* BLEU Card */}
            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-blue-400 uppercase tracking-wider">BLEU</span>
                  <span className="text-[9px] font-mono text-gray-500">BP: {liveResults.bleu.brevityPenalty}</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.bleu.score * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">
                  Raw: {liveResults.bleu.score}
                </p>
              </div>
              <div className="mt-3 pt-2 border-t border-gray-800 text-[9px] font-mono text-gray-400 space-y-1">
                <div className="flex justify-between">
                  <span>P1 / P2:</span>
                  <span>{liveResults.bleu.p1} / {liveResults.bleu.p2}</span>
                </div>
                <div className="flex justify-between">
                  <span>P3 / P4:</span>
                  <span>{liveResults.bleu.p3} / {liveResults.bleu.p4}</span>
                </div>
              </div>
            </div>

            {/* ROUGE Card */}
            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-green-400 uppercase tracking-wider">ROUGE</span>
                  <div className="flex gap-1 text-[9px] font-mono">
                    <button 
                      onClick={() => setActiveRougeTab('rougeL')}
                      className={`px-1 rounded ${activeRougeTab === 'rougeL' ? 'bg-green-900/50 text-green-300' : 'text-gray-500'}`}
                    >
                      L
                    </button>
                    <button 
                      onClick={() => setActiveRougeTab('rouge1')}
                      className={`px-1 rounded ${activeRougeTab === 'rouge1' ? 'bg-green-900/50 text-green-300' : 'text-gray-500'}`}
                    >
                      1
                    </button>
                    <button 
                      onClick={() => setActiveRougeTab('rouge2')}
                      className={`px-1 rounded ${activeRougeTab === 'rouge2' ? 'bg-green-900/50 text-green-300' : 'text-gray-500'}`}
                    >
                      2
                    </button>
                  </div>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.rouge[activeRougeTab].f1 * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">
                  {activeRougeTab.toUpperCase()} F1: {liveResults.rouge[activeRougeTab].f1}
                </p>
              </div>
              <div className="mt-3 pt-2 border-t border-gray-800 text-[9px] font-mono text-gray-400 space-y-1">
                <div className="flex justify-between">
                  <span>Prec:</span>
                  <span>{liveResults.rouge[activeRougeTab].precision}</span>
                </div>
                <div className="flex justify-between">
                  <span>Rec:</span>
                  <span>{liveResults.rouge[activeRougeTab].recall}</span>
                </div>
              </div>
            </div>

            {/* METEOR Card */}
            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-purple-400 uppercase tracking-wider">METEOR</span>
                  <span className="text-[9px] font-mono text-gray-500">M: {liveResults.meteor.matches}</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.meteor.score * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">
                  F-mean: {liveResults.meteor.fMean}
                </p>
              </div>
              <div className="mt-3 pt-2 border-t border-gray-800 text-[9px] font-mono text-gray-400 space-y-1">
                <div className="flex justify-between">
                  <span>Chunks:</span>
                  <span>{liveResults.meteor.chunks}</span>
                </div>
                <div className="flex justify-between">
                  <span>Penalty:</span>
                  <span>{liveResults.meteor.penalty}</span>
                </div>
              </div>
            </div>

            {/* BERTScore Card */}
            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-amber-400 uppercase tracking-wider">BERTScore</span>
                  <span className="text-[9px] font-mono text-gray-500">Embed</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.bert.f1 * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">
                  Semantic F1: {liveResults.bert.f1}
                </p>
              </div>
              <div className="mt-3 pt-2 border-t border-gray-800 text-[9px] font-mono text-gray-400 space-y-1">
                <div className="flex justify-between">
                  <span>Prec:</span>
                  <span>{liveResults.bert.precision}</span>
                </div>
                <div className="flex justify-between">
                  <span>Recall:</span>
                  <span>{liveResults.bert.recall}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* API Credentials */}
      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-6 py-4 border-b border-gray-800 bg-[#16191F] flex items-center gap-3">
          <Key className="w-4 h-4 text-gray-400" />
          <h2 className="text-sm font-bold text-gray-300">API Credentials</h2>
        </div>
        
        <div className="p-6 space-y-4">
          <div className="space-y-1.5">
            <label className="text-xs font-bold text-gray-400 uppercase">Hugging Face Access Token</label>
            <input 
              type="password" 
              value={hfToken}
              onChange={(e) => setHfToken(e.target.value)}
              className="w-full bg-[#0A0B0E] border border-gray-700 text-sm text-gray-300 rounded px-3 py-2 outline-none focus:border-blue-500 transition-colors font-mono"
              placeholder="hf_..."
            />
            <p className="text-[10px] text-gray-500">Required to pull private datasets and use Inference API models.</p>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-bold text-gray-400 uppercase">OpenAI API Key</label>
            <input 
              type="password" 
              value={openaiToken}
              onChange={(e) => setOpenaiToken(e.target.value)}
              className="w-full bg-[#0A0B0E] border border-gray-700 text-sm text-gray-300 rounded px-3 py-2 outline-none focus:border-blue-500 transition-colors font-mono"
              placeholder="sk-..."
            />
            <p className="text-[10px] text-gray-500">Required for running evaluations using GPT models as a baseline.</p>
          </div>
        </div>
      </div>

      {/* Evaluation Safety Defaults */}
      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-6 py-4 border-b border-gray-800 bg-[#16191F] flex items-center gap-3">
          <Shield className="w-4 h-4 text-gray-400" />
          <h2 className="text-sm font-bold text-gray-300">Evaluation Safety Defaults</h2>
        </div>
        <div className="p-6 space-y-3">
          <label className="flex items-center gap-3 cursor-pointer">
            <input type="checkbox" defaultChecked className="w-4 h-4 rounded bg-[#0A0B0E] border-gray-700 text-blue-600 focus:ring-blue-500" />
            <span className="text-xs text-gray-300">Automatically run toxicity checks on generative outputs</span>
          </label>
          <label className="flex items-center gap-3 cursor-pointer">
            <input type="checkbox" defaultChecked className="w-4 h-4 rounded bg-[#0A0B0E] border-gray-700 text-blue-600 focus:ring-blue-500" />
            <span className="text-xs text-gray-300">Anonymize dataset samples in visual logs</span>
          </label>
        </div>
      </div>
    </div>
  );
}
