import React from 'react';
import { Activity, FlaskConical, Database, Settings, Code2, FileDown } from 'lucide-react';

import { HFDatasetSummary } from '../services/datasetsApi';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  savedDatasets?: HFDatasetSummary[];
  onSelectDataset?: (datasetId: string) => void;
}

export function Sidebar({ activeTab, setActiveTab, savedDatasets = [], onSelectDataset }: SidebarProps) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: Activity },
    { id: 'experiments', label: 'Experiments', icon: FlaskConical },
    { id: 'metrics', label: 'Metrics Engine', icon: Code2 },
    { id: 'datasets', label: 'HF Datasets', icon: Database },
    { id: 'python', label: 'Export Data', icon: FileDown },
  ];

  return (
    <aside className="w-56 border-r border-gray-800 bg-[#0F1116] flex flex-col shrink-0 h-full">
      <div className="p-4 space-y-6 flex-1 overflow-y-auto">
        <div>
          <h3 className="text-[10px] font-bold text-gray-500 uppercase tracking-widest mb-3">Navigation</h3>
          <div className="space-y-1">
            {navItems.map((item) => (
              <div
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center justify-between text-xs p-2 rounded transition-colors cursor-pointer border border-transparent ${
                  activeTab === item.id
                    ? 'bg-blue-500/10 text-blue-400 border-l-2 border-blue-500'
                    : 'text-gray-400 hover:bg-gray-800'
                }`}
              >
                <div className="flex items-center">
                  <item.icon className="w-3 h-3 mr-2" />
                  <span className="truncate">{item.label}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div>
          <h3 className="text-[10px] font-bold text-gray-500 uppercase tracking-widest mb-3">Datasets</h3>
          <div className="space-y-1">
            {savedDatasets.length === 0 ? (
              <div className="text-[11px] text-gray-600 px-2 py-1">No saved datasets</div>
            ) : (
              savedDatasets.slice(0, 6).map((ds) => {
                const count = ds.num_rows
                  ? ds.num_rows >= 1000
                    ? `${(ds.num_rows / 1000).toFixed(1)}k`
                    : String(ds.num_rows)
                  : ds.downloads >= 1000
                  ? `${(ds.downloads / 1000).toFixed(0)}k`
                  : '';
                return (
                  <div
                    key={ds.id}
                    onClick={() => onSelectDataset?.(ds.id)}
                    title={ds.id}
                    className="flex items-center justify-between gap-2 text-xs p-2 hover:bg-gray-800 rounded transition-colors cursor-pointer text-gray-400 hover:text-white"
                  >
                    <span className="truncate font-mono text-[11px]">{ds.id.split('/').pop()}</span>
                    {count && <span className="text-[9px] font-mono text-gray-500 shrink-0">{count}</span>}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      <div className="mt-auto p-4 border-t border-gray-800">
        <div 
          onClick={() => setActiveTab('settings')}
          className={`flex items-center justify-between text-xs p-2 rounded transition-colors cursor-pointer mb-2 ${
            activeTab === 'settings' 
              ? 'bg-blue-500/10 text-blue-400' 
              : 'hover:bg-gray-800 text-gray-400'
          }`}
        >
          <div className="flex items-center">
            <Settings className="w-3 h-3 mr-2" />
            <span>Settings</span>
          </div>
        </div>
        <div className="text-[10px] font-mono text-gray-600 mb-1">v2.4.1-stable</div>
        <div className="flex items-center space-x-2">
          <div className="w-2 h-2 rounded-full bg-gray-700"></div>
          <div className="w-2 h-2 rounded-full bg-gray-700"></div>
          <div className="w-2 h-2 rounded-full bg-blue-500"></div>
        </div>
      </div>
    </aside>
  );
}
