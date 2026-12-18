import React, { useState } from 'react';
import { Database, Plus, Trash2, CheckCircle2, HardDrive, Cloud } from 'lucide-react';

interface Source {
  id: string;
  name: string;
  type: string;
  icon: React.ElementType;
  connected: boolean;
}

export function DatasetSources() {
  const [sources, setSources] = useState<Source[]>([
    { id: 'hf', name: 'Hugging Face Datasets', type: 'API Integration', icon: Cloud, connected: true },
    { id: 'kaggle', name: 'Kaggle Datasets', type: 'API Integration', icon: Database, connected: false },
    { id: 's3', name: 'AWS S3 Bucket', type: 'Cloud Storage', icon: Cloud, connected: false },
    { id: 'gcs', name: 'Google Cloud Storage', type: 'Cloud Storage', icon: Cloud, connected: false },
    { id: 'local', name: 'Local Database (PostgreSQL)', type: 'Database', icon: HardDrive, connected: false },
  ]);

  const toggleConnection = (id: string) => {
    setSources(sources.map(s => s.id === id ? { ...s, connected: !s.connected } : s));
  };

  return (
    <div className="space-y-6">
      <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">Dataset Integrations</div>
      
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {sources.map(source => (
          <div key={source.id} className={`p-5 rounded border flex flex-col justify-between transition-colors ${source.connected ? 'bg-[#16191F] border-blue-500/50' : 'bg-[#0F1116] border-gray-800'}`}>
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-3">
                <div className={`w-10 h-10 rounded flex items-center justify-center shrink-0 ${source.connected ? 'bg-blue-900/30 text-blue-400' : 'bg-gray-800 text-gray-500'}`}>
                  {source.id === 'hf' ? <span className="text-xl">🤗</span> : <source.icon className="w-5 h-5" />}
                </div>
                <div>
                  <h3 className={`text-sm font-bold ${source.connected ? 'text-white' : 'text-gray-400'}`}>{source.name}</h3>
                  <p className="text-[10px] text-gray-500 font-mono mt-0.5">{source.type}</p>
                </div>
              </div>
              {source.connected && (
                <div className="flex items-center gap-1 bg-green-500/10 text-green-400 px-2 py-1 rounded text-[10px] font-bold uppercase tracking-wider">
                  <CheckCircle2 className="w-3 h-3" /> Active
                </div>
              )}
            </div>
            
            <div className="mt-6 flex justify-end">
              {source.connected ? (
                <button 
                  onClick={() => toggleConnection(source.id)}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded border border-red-500/30 text-red-400 hover:bg-red-500/10 text-[10px] font-bold uppercase transition-colors"
                >
                  <Trash2 className="w-3 h-3" /> Disconnect
                </button>
              ) : (
                <button 
                  onClick={() => toggleConnection(source.id)}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-gray-800 hover:bg-gray-700 text-gray-300 text-[10px] font-bold uppercase transition-colors"
                >
                  <Plus className="w-3 h-3" /> Connect Source
                </button>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
