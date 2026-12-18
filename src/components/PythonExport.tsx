import React from 'react';
import { Download, FileSpreadsheet } from 'lucide-react';
import { Experiment } from '../types';

interface PythonExportProps {
  experiments: Experiment[];
}

export function PythonExport({ experiments }: PythonExportProps) {
  const downloadCSV = () => {
    const headers = ['Experiment ID', 'Experiment Name', 'Date', 'Dataset', 'Status', 'Model', 'Metric', 'Score'];
    const rows = [headers.join(',')];

    experiments.forEach(exp => {
      if (exp.results) {
        Object.entries(exp.results).forEach(([model, metrics]) => {
          Object.entries(metrics).forEach(([metric, score]) => {
            rows.push([
              exp.id,
              `"${exp.name.replace(/"/g, '""')}"`,
              exp.createdAt || '',
              `"${exp.dataset.replace(/"/g, '""')}"`,
              exp.status,
              `"${model.replace(/"/g, '""')}"`,
              metric,
              score
            ].join(','));
          });
        });
      }
    });

    const csvContent = rows.join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `eval_results_${new Date().toISOString().split('T')[0]}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider mb-1">Data Export</div>

      <div className="bg-[#0F1116] rounded border border-gray-800 p-4 sm:p-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="w-10 h-10 rounded bg-blue-900/30 border border-blue-500/30 flex items-center justify-center shrink-0">
            <FileSpreadsheet className="w-5 h-5 text-blue-400" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-gray-300">Download Results CSV</h3>
            <p className="text-xs text-gray-500 mt-1">Export all historical evaluation results across your experiments as a structured spreadsheet.</p>
          </div>
        </div>
        <button
          onClick={downloadCSV}
          disabled={experiments.length === 0}
          className="w-full sm:w-auto flex items-center justify-center gap-2 px-4 py-2 rounded bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold uppercase transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
        >
          <Download className="w-4 h-4" />
          Export CSV
        </button>
      </div>
    </div>
  );
}
