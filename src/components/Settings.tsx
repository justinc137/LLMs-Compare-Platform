import React, { useState, useMemo } from 'react';
import { Key, Save, Shield, Sparkles, CheckCircle2, ArrowRight, Sliders } from 'lucide-react';
import { calculateBleu, calculateRouge, calculateMeteor, calculateBertScore } from '../utils/metrics';

interface MetricPreset {
  id: string;
  name: string;
  badge: string;
  description: string;
}

const METRIC_PRESETS: MetricPreset[] = [
  {
    id: 'hybrid',
    name: 'Semantic & Lexical Hybrid',
    badge: 'Recommended',
    description: 'Blends 40% BERTScore (meaning) with 30% METEOR and 30% ROUGE-L (structure and recall).',
  },
  {
    id: 'precision_bleu',
    name: 'Precision-Guarded BLEU-4',
    badge: 'Translation & Strict',
    description: 'Combines 60% BLEU-4 precision with 40% ROUGE-L recall.',
  },
  {
    id: 'meteor_grounded',
    name: 'METEOR Groundedness',
    badge: 'Recall & Factuality',
    description: 'Combines 65% METEOR with 35% BERTScore recall to penalize unsupported text.',
  },
  {
    id: 'bertscore_semantic',
    name: 'BERTScore Semantic Match',
    badge: 'Contextual AI',
    description: 'Uses BERTScore F1 to tolerate paraphrasing while preserving meaning.',
  },
  {
    id: 'simple_ratio',
    name: 'Length-Constrained Ratio',
    badge: 'Baseline',
    description: 'Lightweight word overlap (70%) and output length ratio (30%) check.',
  },
];

interface SettingsProps {
  onOpenMetricsEngine?: () => void;
}

export function Settings({ onOpenMetricsEngine }: SettingsProps) {
  const [hfToken, setHfToken] = useState('hf_xxxxxxxxxxxxxxxxxxxx');
  const [openaiToken, setOpenaiToken] = useState('');
  const [saved, setSaved] = useState(false);
  const [activePresetId, setActivePresetId] = useState('hybrid');

  const [testOutput, setTestOutput] = useState(
    'The quick brown fox leaps swiftly over the sleepy dog in the yard.'
  );
  const [testReference, setTestReference] = useState(
    'The quick brown fox jumps gracefully over the lazy sleeping dog in the garden.'
  );
  const [activeRougeTab, setActiveRougeTab] = useState<'rougeL' | 'rouge1' | 'rouge2'>('rougeL');

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const activePreset = METRIC_PRESETS.find((p) => p.id === activePresetId) || METRIC_PRESETS[0];

  const liveResults = useMemo(() => {
    const bleu = calculateBleu(testOutput, testReference);
    const rouge = calculateRouge(testOutput, testReference);
    const meteor = calculateMeteor(testOutput, testReference);
    const bert = calculateBertScore(testOutput, testReference);

    let customScore = 0;
    if (activePresetId === 'hybrid') {
      customScore = 0.4 * bert.f1 + 0.3 * meteor.score + 0.3 * rouge.rougeL.f1;
    } else if (activePresetId === 'precision_bleu') {
      customScore = 0.6 * bleu.score + 0.4 * rouge.rougeL.f1;
    } else if (activePresetId === 'meteor_grounded') {
      customScore = 0.65 * meteor.score + 0.35 * bert.recall;
    } else if (activePresetId === 'bertscore_semantic') {
      customScore = bert.f1;
    } else {
      const outToks = new Set(testOutput.toLowerCase().split(/\s+/).filter(Boolean));
      const refToks = new Set(testReference.toLowerCase().split(/\s+/).filter(Boolean));
      const overlap = refToks.size > 0 ? Array.from(outToks).filter((t) => refToks.has(t)).length / refToks.size : 0;
      const lenRatio =
        Math.max(testOutput.length, testReference.length) > 0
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
  }, [testOutput, testReference, activePresetId]);

  return (
    <div className="space-y-6 max-w-5xl">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">Evaluation Configuration</div>
          <h1 className="text-lg font-bold text-white tracking-tight">Metrics &amp; Framework Settings</h1>
        </div>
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

      {/* Scoring Preset Selector (no redundant raw code editor) */}
      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-6 py-4 border-b border-gray-800 bg-[#16191F] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded bg-blue-500/10 border border-blue-500/30 flex items-center justify-center">
              <Sliders className="w-4 h-4 text-blue-400" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-gray-200">Default Scoring Preset</h2>
              <p className="text-[10px] text-gray-500">Choose how baseline evaluations blend standard NLP metrics.</p>
            </div>
          </div>
          {onOpenMetricsEngine && (
            <button
              onClick={onOpenMetricsEngine}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded border border-gray-700 hover:bg-gray-800 text-[10px] font-bold uppercase text-blue-400 hover:text-blue-300 transition-colors"
            >
              Open Metrics Engine <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        <div className="p-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
            {METRIC_PRESETS.map((preset) => {
              const isSelected = activePresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  onClick={() => setActivePresetId(preset.id)}
                  className={`text-left p-3 rounded border transition-all ${
                    isSelected
                      ? 'border-blue-500 bg-blue-500/10 text-white'
                      : 'border-gray-800 bg-[#0A0B0E] text-gray-400 hover:border-gray-700 hover:bg-gray-900'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span className={`text-xs font-bold ${isSelected ? 'text-blue-400' : 'text-gray-300'}`}>
                      {preset.name}
                    </span>
                    <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-gray-800 text-gray-400 shrink-0">
                      {preset.badge}
                    </span>
                  </div>
                  <p className="text-[10px] text-gray-500 leading-relaxed">{preset.description}</p>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Live Metric Test Bench */}
      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-6 py-4 border-b border-gray-800 bg-[#16191F] flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded bg-purple-500/10 border border-purple-500/30 flex items-center justify-center">
              <Sparkles className="w-4 h-4 text-purple-400" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-gray-200">Live Metric Test Bench</h2>
              <p className="text-[10px] text-gray-500">Compare a model output against a reference text across all metrics.</p>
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
                <span className="text-gray-600 font-mono text-[9px]">{testOutput.split(/\s+/).filter(Boolean).length} words</span>
              </label>
              <textarea
                value={testOutput}
                onChange={(e) => setTestOutput(e.target.value)}
                rows={3}
                className="w-full bg-[#0A0B0E] border border-gray-800 focus:border-blue-500 rounded p-3 text-xs text-gray-200 outline-none"
                placeholder="Enter model generated candidate text..."
              />
            </div>
            <div className="space-y-1.5">
              <label className="text-[10px] font-bold text-gray-400 uppercase tracking-widest flex items-center justify-between">
                <span>Reference Text (Ground Truth)</span>
                <span className="text-gray-600 font-mono text-[9px]">{testReference.split(/\s+/).filter(Boolean).length} words</span>
              </label>
              <textarea
                value={testReference}
                onChange={(e) => setTestReference(e.target.value)}
                rows={3}
                className="w-full bg-[#0A0B0E] border border-gray-800 focus:border-blue-500 rounded p-3 text-xs text-gray-200 outline-none"
                placeholder="Enter gold standard reference text..."
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 pt-2">
            <div className="bg-[#141824] border border-blue-500/40 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-blue-400 uppercase tracking-wider">Preset Score</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.customScore * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-400 mt-0.5 font-mono">Score: {liveResults.customScore}</p>
              </div>
              <div className="mt-3 pt-2 border-t border-gray-800/80 text-[9px] text-gray-400 truncate" title={activePreset.name}>
                {activePreset.name}
              </div>
            </div>

            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-blue-400 uppercase tracking-wider">BLEU</span>
                  <span className="text-[9px] font-mono text-gray-500">BP: {liveResults.bleu.brevityPenalty}</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.bleu.score * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">Raw: {liveResults.bleu.score}</p>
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

            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-green-400 uppercase tracking-wider">ROUGE</span>
                  <div className="flex gap-1 text-[9px] font-mono">
                    {(['rougeL', 'rouge1', 'rouge2'] as const).map((tab) => (
                      <button
                        key={tab}
                        onClick={() => setActiveRougeTab(tab)}
                        className={`px-1 rounded ${activeRougeTab === tab ? 'bg-green-900/50 text-green-300' : 'text-gray-500'}`}
                      >
                        {tab.replace('rouge', '')}
                      </button>
                    ))}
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

            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-purple-400 uppercase tracking-wider">METEOR</span>
                  <span className="text-[9px] font-mono text-gray-500">M: {liveResults.meteor.matches}</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.meteor.score * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">F-mean: {liveResults.meteor.fMean}</p>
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

            <div className="bg-[#0A0B0E] border border-gray-800 rounded p-3 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-amber-400 uppercase tracking-wider">BERTScore</span>
                  <span className="text-[9px] font-mono text-gray-500">Embed</span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-1">
                  {(liveResults.bert.f1 * 100).toFixed(1)}%
                </div>
                <p className="text-[9px] text-gray-500 font-mono mt-0.5">Semantic F1: {liveResults.bert.f1}</p>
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
