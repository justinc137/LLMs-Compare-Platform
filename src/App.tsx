import React, { useState } from 'react';
import { Menu } from 'lucide-react';
import { Sidebar } from './components/Sidebar';
import { Dashboard } from './components/Dashboard';
import { ExperimentBuilder } from './components/ExperimentBuilder';
import { PythonExport } from './components/PythonExport';
import { DatasetSources } from './components/DatasetSources';
import { Settings } from './components/Settings';
import { initialExperiments } from './data';
import { Experiment } from './types';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [experiments, setExperiments] = useState<Experiment[]>(initialExperiments);
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  const handleRunBatch = (newExps: Partial<Experiment>[]) => {
    const exps = newExps.map((newExp, index) => {
      const exp: Experiment = {
        ...newExp,
        id: `exp-${Date.now()}-${index}`,
        status: 'completed', // Simulate immediate completion for now
        createdAt: new Date().toISOString().split('T')[0],
        results: {}
      } as Experiment;
      
      const metricsToEval = (newExp.metrics && newExp.metrics.length > 0)
        ? newExp.metrics
        : ['accuracy', 'relevance', 'fluency', 'bleu', 'rouge', 'meteor', 'bertscore', 'custom'];

      newExp.models?.forEach((model) => {
        const modelResults: Record<string, number> = {};
        metricsToEval.forEach((metric) => {
          // Calibrated realistic baseline distributions for each metric
          if (metric === 'bleu') {
            modelResults[metric] = Math.round((Math.random() * 0.25 + 0.55) * 100) / 100;
          } else if (metric === 'rouge') {
            modelResults[metric] = Math.round((Math.random() * 0.2 + 0.65) * 100) / 100;
          } else if (metric === 'meteor') {
            modelResults[metric] = Math.round((Math.random() * 0.2 + 0.62) * 100) / 100;
          } else if (metric === 'bertscore') {
            modelResults[metric] = Math.round((Math.random() * 0.15 + 0.80) * 100) / 100;
          } else {
            modelResults[metric] = Math.round((Math.random() * 0.2 + 0.7) * 100) / 100;
          }
        });
        exp.results![model] = modelResults;
      });
      return exp;
    });

    setExperiments(prev => [...exps.reverse(), ...prev]);
    setActiveTab('dashboard');
  };

  return (
    <div className="flex flex-col h-screen bg-[#0A0B0E] text-gray-300 font-sans overflow-hidden">
      <header className="flex items-center justify-between px-4 sm:px-6 h-14 border-b border-gray-800 bg-[#0F1116] shrink-0">
        <div className="flex items-center space-x-3 sm:space-x-4">
          <button onClick={() => setIsSidebarOpen(true)} className="md:hidden text-gray-400 hover:text-white p-1">
            <Menu className="w-5 h-5" />
          </button>
          <div className="flex items-center space-x-2">
            <div className="w-6 h-6 bg-blue-600 rounded flex items-center justify-center">
              <span className="text-[10px] font-bold text-white">λ</span>
            </div>
            <span className="text-sm font-semibold text-white tracking-tight hidden sm:block">EVAL-CORE</span>
          </div>
          <div className="h-4 w-[1px] bg-gray-800 hidden sm:block"></div>
          <div className="text-xs text-gray-500 hidden sm:block">
            <span className="hover:text-blue-400 cursor-pointer">Projects</span> / <span className="text-gray-300 font-medium">Main</span>
          </div>
        </div>
        <div className="flex items-center space-x-2 sm:space-x-3">
          <div className="hidden sm:flex items-center bg-gray-900 border border-gray-800 rounded px-2 py-1 space-x-2">
            <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></div>
            <span className="text-[10px] font-mono text-green-500">KERNEL ACTIVE</span>
          </div>
          <button onClick={() => setActiveTab('experiments')} className="bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold px-3 sm:px-4 py-1.5 rounded transition-colors whitespace-nowrap">
            NEW EXPERIMENT
          </button>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden relative">
        {isSidebarOpen && (
          <div className="fixed inset-0 bg-black/60 z-40 md:hidden" onClick={() => setIsSidebarOpen(false)} />
        )}
        
        <div className={`fixed inset-y-0 left-0 z-50 transform transition-transform duration-200 ease-in-out bg-[#0F1116] md:relative md:translate-x-0 h-full ${isSidebarOpen ? 'translate-x-0' : '-translate-x-full'}`}>
          <Sidebar activeTab={activeTab} setActiveTab={(t) => { setActiveTab(t); setIsSidebarOpen(false); }} />
        </div>
        
        <main className="flex-1 p-4 sm:p-6 space-y-6 overflow-y-auto bg-[#0A0B0E] w-full">
          {activeTab === 'dashboard' && <Dashboard experiments={experiments} />}
          {activeTab === 'experiments' && <ExperimentBuilder onRunBatch={handleRunBatch} />}
          {activeTab === 'python' && <PythonExport experiments={experiments} />}
          {activeTab === 'datasets' && <DatasetSources />}
          {activeTab === 'settings' && <Settings />}
        </main>
      </div>
    </div>
  );
}
