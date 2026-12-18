import React, { useMemo, useState, useEffect } from 'react';
import { Experiment } from '../types';
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar } from 'recharts';
import { AlertCircle, CheckCircle2, Clock } from 'lucide-react';

interface DashboardProps {
  experiments: Experiment[];
}

const COLORS = ['#3b82f6', '#22c55e', '#a855f7', '#f59e0b', '#ec4899', '#ef4444', '#06b6d4'];

const METRIC_DESCRIPTIONS: Record<string, string> = {
  accuracy: 'Measures the proportion of correct predictions against the reference.',
  relevance: 'Measures how well the output addresses the prompt contextually.',
  fluency: 'Measures the grammatical correctness, naturalness, and readability.',
  bleu: 'Bilingual Evaluation Understudy: Modified n-gram precision geometric mean with brevity penalty.',
  rouge: 'Recall-Oriented Understudy for Gisting Evaluation: Longest Common Subsequence (ROUGE-L) F1 measure.',
  meteor: 'Metric for Evaluation of Translation with Explicit ORdering: Harmonic mean with stem matching and chunk penalty.',
  bertscore: 'BERTScore: Contextual token embedding cosine similarity measuring semantic equivalence.',
  custom: 'User-defined custom evaluation metric or injected Python function.'
};

const StatusBadge = ({ status }: { status: Experiment['status'] }) => {
  if (status === 'completed') {
    return (
      <div className="flex items-center gap-1.5 px-2 py-1 bg-green-500/10 text-green-400 border border-green-500/20 rounded w-fit">
        <CheckCircle2 className="w-3 h-3" />
        <span className="text-[10px] font-bold uppercase tracking-wider">Success</span>
      </div>
    );
  }
  if (status === 'failed') {
    return (
      <div className="flex items-center gap-1.5 px-2 py-1 bg-red-500/10 text-red-400 border border-red-500/20 rounded w-fit">
        <AlertCircle className="w-3 h-3" />
        <span className="text-[10px] font-bold uppercase tracking-wider">Failed</span>
      </div>
    );
  }
  if (status === 'running') {
    return (
      <div className="flex items-center gap-1.5 px-2 py-1 bg-amber-500/10 text-amber-400 border border-amber-500/20 rounded w-fit">
        <Clock className="w-3 h-3" />
        <span className="text-[10px] font-bold uppercase tracking-wider">Running</span>
      </div>
    );
  }
  return (
    <div className="flex items-center gap-1.5 px-2 py-1 bg-gray-500/10 text-gray-400 border border-gray-500/20 rounded w-fit">
      <span className="text-[10px] font-bold uppercase tracking-wider">Draft</span>
    </div>
  );
};

export function Dashboard({ experiments }: DashboardProps) {
  const completedExperiments = experiments.filter((e) => e.status === 'completed');
  const latestExp = completedExperiments[0];

  const [selectedMatrixExps, setSelectedMatrixExps] = useState<string[]>(
    completedExperiments.slice(0, 3).map(e => e.id)
  );

  const toggleMatrixExp = (id: string) => {
    setSelectedMatrixExps(prev => 
      prev.includes(id) ? prev.filter(e => e !== id) : [...prev, id]
    );
  };

  const matrixExperiments = useMemo(() => {
    return completedExperiments.filter(e => selectedMatrixExps.includes(e.id));
  }, [completedExperiments, selectedMatrixExps]);

  const uniqueModels = useMemo(() => {
    const models = new Set<string>();
    completedExperiments.forEach(exp => exp.models.forEach(m => models.add(m)));
    return Array.from(models).sort();
  }, [completedExperiments]);

  const [selectedTrendModel, setSelectedTrendModel] = useState<string>(uniqueModels[0] || '');

  useEffect(() => {
    if (!selectedTrendModel && uniqueModels.length > 0) {
      setSelectedTrendModel(uniqueModels[0]);
    }
  }, [uniqueModels, selectedTrendModel]);

  // Derive global metrics dynamically
  const { meanAccuracy, topModelName } = useMemo(() => {
    let totalAcc = 0;
    let accCount = 0;
    let modelScores: Record<string, number[]> = {};

    completedExperiments.forEach(exp => {
      if (exp.results) {
        exp.models.forEach(m => {
          const acc = exp.results![m]?.accuracy;
          if (acc !== undefined) {
            totalAcc += acc;
            accCount++;
            if (!modelScores[m]) modelScores[m] = [];
            modelScores[m].push(acc);
          }
        });
      }
    });

    const overallMean = accCount > 0 ? (totalAcc / accCount) * 100 : 0;
    
    let bestModel = 'N/A';
    let bestScore = 0;
    Object.entries(modelScores).forEach(([m, scores]) => {
      const avg = scores.reduce((a, b) => a + b, 0) / scores.length;
      if (avg > bestScore) {
        bestScore = avg;
        bestModel = m;
      }
    });

    return { meanAccuracy: overallMean, topModelName: bestModel };
  }, [completedExperiments]);

  const formatMetricLabel = (m: string) => {
    const lower = m.toLowerCase();
    if (lower === 'bleu') return 'BLEU';
    if (lower === 'rouge') return 'ROUGE-L';
    if (lower === 'meteor') return 'METEOR';
    if (lower === 'bertscore') return 'BERTScore';
    return m.charAt(0).toUpperCase() + m.slice(1);
  };

  // Transform data for charts
  const chartData = useMemo(() => {
    if (!latestExp?.results) return [];
    
    // Discover all metric keys present in latestExp
    const metricKeysSet = new Set<string>();
    latestExp.models.forEach(model => {
      if (latestExp.results?.[model]) {
        Object.keys(latestExp.results[model]).forEach(k => metricKeysSet.add(k));
      }
    });

    const defaultOrder = ['accuracy', 'bleu', 'rouge', 'meteor', 'bertscore', 'relevance', 'fluency', 'custom'];
    const sortedMetrics = Array.from(metricKeysSet).sort((a, b) => {
      const ia = defaultOrder.indexOf(a);
      const ib = defaultOrder.indexOf(b);
      return (ia !== -1 ? ia : 99) - (ib !== -1 ? ib : 99);
    });

    return sortedMetrics.map(metric => {
      const dataPoint: any = { 
        metric: formatMetricLabel(metric),
        rawMetric: metric.toLowerCase()
      };
      latestExp.models.forEach(model => {
        dataPoint[model] = latestExp.results![model]?.[metric] ? latestExp.results![model][metric] * 100 : 0;
      });
      return dataPoint;
    }).filter(dp => latestExp.models.some(m => dp[m] > 0)); // Only show metrics that have data
  }, [latestExp]);

  const singleModelTrendData = useMemo(() => {
    if (!selectedTrendModel) return [];
    const exps = [...completedExperiments]
      .filter(e => e.models.includes(selectedTrendModel))
      .sort((a, b) => new Date(a.createdAt || 0).getTime() - new Date(b.createdAt || 0).getTime())
      .slice(-5);

    return exps.map(exp => ({
      name: exp.name,
      date: exp.createdAt || 'N/A',
      Accuracy: exp.results?.[selectedTrendModel]?.accuracy ? exp.results[selectedTrendModel].accuracy * 100 : 0,
      Relevance: exp.results?.[selectedTrendModel]?.relevance ? exp.results[selectedTrendModel].relevance * 100 : 0,
      Fluency: exp.results?.[selectedTrendModel]?.fluency ? exp.results[selectedTrendModel].fluency * 100 : 0,
    }));
  }, [completedExperiments, selectedTrendModel]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-[#16191F] border border-gray-800 p-4 rounded">
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">Total Experiments</div>
          <div className="text-2xl font-mono text-white">{experiments.length}</div>
        </div>
        <div className="bg-[#16191F] border border-gray-800 p-4 rounded">
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">Completed</div>
          <div className="text-2xl font-mono text-white">{completedExperiments.length}</div>
        </div>
        <div className="bg-[#16191F] border border-gray-800 p-4 rounded">
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">Global Mean Accuracy</div>
          <div className="text-2xl font-mono text-white">{meanAccuracy.toFixed(2)}<span className="text-xs text-gray-500 ml-1">%</span></div>
        </div>
        <div className="bg-[#16191F] border border-gray-800 p-4 rounded">
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">Historically Top Model</div>
          <div className="text-sm font-mono text-white truncate mt-1" title={topModelName}>{topModelName}</div>
        </div>
      </div>

      {singleModelTrendData.length > 0 && (
        <div className="flex-1 bg-[#0F1116] border border-gray-800 rounded flex flex-col overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b border-gray-800 bg-[#16191F]">
            <div className="text-xs font-bold text-gray-400 uppercase">MODEL DEGRADATION TRACKER (LAST 5 RUNS)</div>
            <select
              value={selectedTrendModel}
              onChange={(e) => setSelectedTrendModel(e.target.value)}
              className="bg-[#0A0B0E] border border-gray-700 text-xs font-mono text-gray-300 rounded px-2 py-1 outline-none"
            >
              {uniqueModels.map(m => <option key={m} value={m}>{m}</option>)}
            </select>
          </div>
          <div className="p-4 h-[250px] bg-[#16191F]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={singleModelTrendData} margin={{ top: 10, right: 20, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#1f2937" />
                <XAxis dataKey="date" axisLine={false} tickLine={false} tick={{fill: '#9ca3af', fontSize: 10}} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#9ca3af', fontSize: 10}} domain={['auto', 'auto']} />
                <RechartsTooltip 
                  contentStyle={{backgroundColor: '#0F1116', border: '1px solid #1f2937', borderRadius: '4px', color: '#fff'}}
                  itemStyle={{fontSize: '11px', fontFamily: 'monospace'}}
                  labelStyle={{fontSize: '10px', color: '#9ca3af', marginBottom: '4px'}}
                />
                <Legend iconType="circle" wrapperStyle={{ fontSize: '10px', color: '#9ca3af', paddingTop: '10px' }}/>
                <Line type="monotone" name="Accuracy" dataKey="Accuracy" stroke="#3b82f6" strokeWidth={2} dot={{ r: 3, fill: '#3b82f6', strokeWidth: 0 }} activeDot={{ r: 5 }} />
                <Line type="monotone" name="Relevance" dataKey="Relevance" stroke="#22c55e" strokeWidth={2} dot={{ r: 3, fill: '#22c55e', strokeWidth: 0 }} activeDot={{ r: 5 }} />
                <Line type="monotone" name="Fluency" dataKey="Fluency" stroke="#a855f7" strokeWidth={2} dot={{ r: 3, fill: '#a855f7', strokeWidth: 0 }} activeDot={{ r: 5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {latestExp && chartData.length > 0 && (
        <div className="flex-1 bg-[#0F1116] border border-gray-800 rounded flex flex-col overflow-hidden">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between px-4 py-3 border-b border-gray-800 bg-[#16191F] gap-3 sm:gap-0">
            <div className="text-xs font-bold text-gray-400 uppercase truncate">LATEST RUN: {latestExp.name}</div>
            <div className="flex flex-wrap items-center gap-3">
              {latestExp.models.map((m, i) => (
                <div key={m} className="flex items-center space-x-1">
                  <div className="w-2 h-2 rounded-sm" style={{ backgroundColor: COLORS[i % COLORS.length] }}></div>
                  <span className="text-[10px] text-gray-400 max-w-[100px] truncate" title={m}>{m}</span>
                </div>
              ))}
            </div>
          </div>
          
          <div className="p-4 grid grid-cols-1 lg:grid-cols-2 gap-4 lg:h-[300px]">
            <div className="bg-[#16191F] border border-gray-800 rounded p-4 h-[250px] lg:h-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#1f2937" />
                  <XAxis dataKey="metric" axisLine={false} tickLine={false} tick={{fill: '#9ca3af', fontSize: 10}} />
                  <YAxis axisLine={false} tickLine={false} tick={{fill: '#9ca3af', fontSize: 10}} />
                  <RechartsTooltip cursor={{fill: '#1f2937'}} contentStyle={{backgroundColor: '#0F1116', border: '1px solid #1f2937', borderRadius: '4px', color: '#fff'}} />
                  {latestExp.models.map((m, i) => (
                    <Bar key={m} dataKey={m} name={m} fill={COLORS[i % COLORS.length]} radius={[2, 2, 0, 0]} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="bg-[#16191F] border border-gray-800 rounded p-4 h-[250px] lg:h-full">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart cx="50%" cy="50%" outerRadius="70%" data={chartData}>
                  <PolarGrid stroke="#1f2937" />
                  <PolarAngleAxis dataKey="metric" tick={{fill: '#9ca3af', fontSize: 10}} />
                  <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{fill: '#4b5563', fontSize: 10}} />
                  {latestExp.models.map((m, i) => (
                    <Radar key={m} name={m} dataKey={m} stroke={COLORS[i % COLORS.length]} fill={COLORS[i % COLORS.length]} fillOpacity={0.3} />
                  ))}
                  <RechartsTooltip contentStyle={{backgroundColor: '#0F1116', border: '1px solid #1f2937', borderRadius: '4px', color: '#fff'}} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="flex-1 p-0 overflow-x-auto border-t border-gray-800">
            <table className="w-full text-left border-collapse min-w-[600px]">
              <thead className="bg-gray-900/50 text-[10px] text-gray-500 uppercase font-bold sticky top-0">
                <tr>
                  <th className="px-4 py-2 border-b border-gray-800">Metric</th>
                  <th className="px-4 py-2 border-b border-gray-800">Baseline ({latestExp.models[0]})</th>
                  {latestExp.models.slice(1).map(m => (
                    <th key={m} className="px-4 py-2 border-b border-gray-800">Variant ({m})</th>
                  ))}
                </tr>
              </thead>
              <tbody className="text-xs font-mono">
                {chartData.map((data, i) => {
                  const baselineVal = data[latestExp.models[0]];
                  const rawKey = data.rawMetric || data.metric.toLowerCase();
                  const desc = METRIC_DESCRIPTIONS[rawKey] || data.metric;
                  return (
                    <tr key={i} className="border-b border-gray-800/50 hover:bg-gray-800/20">
                      <td className="px-4 py-3 text-gray-400">
                        <span className="border-b border-dotted border-gray-600 cursor-help" title={desc}>
                          {data.metric}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-gray-500">{baselineVal.toFixed(1)}%</td>
                      {latestExp.models.slice(1).map(m => {
                        const variantVal = data[m] || 0;
                        const diff = variantVal - baselineVal;
                        return (
                          <td key={m} className="px-4 py-3">
                            <span className="text-white mr-2">{variantVal.toFixed(1)}%</span>
                            <span className={`text-[10px] font-bold ${diff > 0 ? 'text-green-500' : diff < 0 ? 'text-red-500' : 'text-gray-500'}`}>
                              {diff > 0 ? '+' : ''}{diff.toFixed(1)}%
                            </span>
                          </td>
                        );
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {completedExperiments.length > 0 && (
        <div className="flex-1 bg-[#0F1116] border border-gray-800 rounded flex flex-col overflow-hidden">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between px-4 py-3 border-b border-gray-800 bg-[#16191F] gap-3 sm:gap-0">
            <div className="text-xs font-bold text-gray-400 uppercase">MODEL AUDIT MATRIX</div>
            <div className="flex flex-wrap items-center gap-2">
              {completedExperiments.map(exp => {
                const isSelected = selectedMatrixExps.includes(exp.id);
                return (
                  <button 
                    key={exp.id}
                    onClick={() => toggleMatrixExp(exp.id)}
                    className={`px-2 py-1 text-[10px] font-bold uppercase rounded border transition-colors ${
                      isSelected ? 'bg-blue-600/20 border-blue-500/50 text-blue-400' : 'bg-[#0F1116] border-gray-800 text-gray-500 hover:text-gray-300'
                    }`}
                  >
                    {exp.name}
                  </button>
                )
              })}
            </div>
          </div>
          
          <div className="flex-1 p-0 overflow-x-auto">
            <table className="w-full text-left border-collapse min-w-[800px]">
              <thead className="bg-gray-900/50 text-[10px] text-gray-500 uppercase font-bold sticky top-0 z-20">
                <tr>
                  <th className="px-4 py-3 border-b border-gray-800 bg-[#16191F] sticky left-0 z-30 w-48 shadow-[1px_0_0_0_#1f2937]">Model</th>
                  {matrixExperiments.map(exp => (
                    <th key={exp.id} className="px-4 py-3 border-b border-gray-800">
                      <div className="text-gray-300">{exp.name}</div>
                      <div className="text-[9px] text-gray-600 font-mono mt-0.5">{exp.dataset}</div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="text-xs font-mono">
                {uniqueModels.length === 0 ? (
                   <tr>
                     <td colSpan={matrixExperiments.length + 1} className="px-4 py-8 text-center text-gray-600">Select experiments to view matrix</td>
                   </tr>
                ) : uniqueModels.map((model, i) => (
                  <tr key={model} className="border-b border-gray-800/50 hover:bg-gray-800/20">
                    <td className="px-4 py-3 text-white font-bold bg-[#0F1116] sticky left-0 z-10 border-r border-gray-800/50 shadow-[1px_0_0_0_#1f2937]">
                      {model}
                    </td>
                    {matrixExperiments.map(exp => {
                      const result = exp.results?.[model];
                      if (!result) return <td key={exp.id} className="px-4 py-3 text-gray-700">-</td>;
                      
                      return (
                        <td key={exp.id} className="px-4 py-3">
                          <div className="grid grid-cols-2 gap-x-4 gap-y-1 w-max">
                            {Object.entries(result).map(([metric, rawScore]) => {
                              const score = typeof rawScore === 'number' ? rawScore : Number(rawScore) || 0;
                              const desc = METRIC_DESCRIPTIONS[metric.toLowerCase()] || metric;
                              return (
                                <div key={metric} className="flex items-center justify-between gap-3 text-[10px]">
                                  <span 
                                    className="text-gray-500 uppercase border-b border-dotted border-gray-600 cursor-help" 
                                    title={desc}
                                  >
                                    {metric.slice(0, 3)}
                                  </span>
                                  <span className={`${score > 0.85 ? 'text-green-400' : score > 0.75 ? 'text-blue-400' : 'text-amber-400'}`}>
                                    {(score * 100).toFixed(1)}%
                                  </span>
                                </div>
                              );
                            })}
                          </div>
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

      <div className="bg-[#0F1116] border border-gray-800 rounded overflow-hidden">
        <div className="px-4 py-3 border-b border-gray-800 bg-[#16191F]">
          <div className="text-xs font-bold text-gray-400 uppercase">RECENT EXPERIMENTS</div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[800px]">
            <thead className="bg-gray-900/50 text-[10px] text-gray-500 uppercase font-bold">
              <tr>
                <th className="px-4 py-3 border-b border-gray-800">Experiment Name</th>
                <th className="px-4 py-3 border-b border-gray-800">Status</th>
                <th className="px-4 py-3 border-b border-gray-800">Dataset</th>
                <th className="px-4 py-3 border-b border-gray-800">Models Count</th>
                <th className="px-4 py-3 border-b border-gray-800">Date</th>
              </tr>
            </thead>
            <tbody className="text-xs">
              {experiments.map(exp => (
                <tr key={exp.id} className="border-b border-gray-800/50 hover:bg-gray-800/20">
                  <td className="px-4 py-3 text-gray-300 font-medium">{exp.name}</td>
                  <td className="px-4 py-3"><StatusBadge status={exp.status} /></td>
                  <td className="px-4 py-3 text-gray-500 font-mono text-[10px]">{exp.dataset}</td>
                  <td className="px-4 py-3 text-gray-400">{exp.models.length} Models</td>
                  <td className="px-4 py-3 text-gray-500">{exp.createdAt || 'N/A'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
