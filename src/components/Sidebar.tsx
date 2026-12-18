import React from 'react';
import { Activity, FlaskConical, Database, FileCode2, Settings, FileDown } from 'lucide-react';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
}

export function Sidebar({ activeTab, setActiveTab }: SidebarProps) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: Activity },
    { id: 'experiments', label: 'Experiments', icon: FlaskConical },
    { id: 'datasets', label: 'HF Datasets', icon: Database },
    { id: 'python', label: 'Python SDK & Export', icon: FileCode2 },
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
            <div className="flex items-center justify-between text-xs p-2 hover:bg-gray-800 rounded transition-colors cursor-pointer text-gray-400">
              <span className="truncate">hf:squad_v2</span>
              <span className="text-[9px] text-gray-500">12.4k</span>
            </div>
            <div className="flex items-center justify-between text-xs p-2 hover:bg-gray-800 rounded transition-colors cursor-pointer text-gray-400">
              <span className="truncate">hf:truthful_qa</span>
              <span className="text-[9px] text-gray-600">817</span>
            </div>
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
