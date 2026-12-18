import React, { useState } from 'react';
import { Download, FileSpreadsheet, FileCode, Copy, Check, Terminal, FolderArchive, ArrowRight } from 'lucide-react';
import { Experiment } from '../types';
import { pythonSdkFiles } from '../pythonSdkFiles';
import JSZip from 'jszip';
import { saveAs } from 'file-saver';

interface PythonExportProps {
  experiments: Experiment[];
}

export function PythonExport({ experiments }: PythonExportProps) {
  const [selectedFile, setSelectedFile] = useState<string>('metrics.py');
  const [copied, setCopied] = useState<boolean>(false);
  const [isZipping, setIsZipping] = useState<boolean>(false);

  const fileKeys = Object.keys(pythonSdkFiles);

  const copyToClipboard = () => {
    const code = pythonSdkFiles[selectedFile] || '';
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const downloadZip = async () => {
    setIsZipping(true);
    try {
      const zip = new JSZip();
      const evalCoreFolder = zip.folder('eval_core');
      
      fileKeys.forEach(fileName => {
        if (fileName === 'requirements.txt' || fileName === 'example.py') {
          zip.file(fileName, pythonSdkFiles[fileName]);
        } else if (evalCoreFolder) {
          evalCoreFolder.file(fileName, pythonSdkFiles[fileName]);
        }
      });

      const content = await zip.generateAsync({ type: 'blob' });
      saveAs(content, 'eval_core_python_sdk.zip');
    } catch (err) {
      console.error('Error generating zip:', err);
    } finally {
      setIsZipping(false);
    }
  };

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
    <div className="space-y-6 max-w-5xl">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">Developer &amp; Integration Tools</div>
          <h1 className="text-lg font-bold text-white tracking-tight">Python Evaluation SDK &amp; Data Export</h1>
        </div>
        <div className="flex items-center gap-2">
          <button 
            onClick={downloadZip}
            disabled={isZipping}
            className="flex items-center gap-2 px-3 py-1.5 rounded bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 text-[11px] font-bold uppercase transition-colors"
          >
            <FolderArchive className="w-3.5 h-3.5 text-blue-400" />
            {isZipping ? 'Packaging...' : 'Download SDK (.zip)'}
          </button>
          <button 
            onClick={downloadCSV}
            disabled={experiments.length === 0}
            className="flex items-center gap-2 px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold uppercase transition-colors disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
        </div>
      </div>

      {/* Python SDK Files Browser */}
      <div className="bg-[#0F1116] rounded border border-gray-800 overflow-hidden">
        <div className="flex items-center justify-between px-4 py-3 border-b border-gray-800 bg-[#16191F]">
          <div className="flex items-center gap-2 overflow-x-auto">
            <Terminal className="w-4 h-4 text-blue-400 shrink-0 mr-1" />
            {fileKeys.map((file) => (
              <button
                key={file}
                onClick={() => setSelectedFile(file)}
                className={`px-2.5 py-1 text-xs font-mono rounded transition-colors whitespace-nowrap ${
                  selectedFile === file
                    ? 'bg-blue-600/20 text-blue-400 border border-blue-500/40'
                    : 'text-gray-400 hover:text-gray-200 hover:bg-gray-800'
                }`}
              >
                {file}
              </button>
            ))}
          </div>

          <button
            onClick={copyToClipboard}
            className="flex items-center gap-1.5 text-xs text-gray-400 hover:text-white px-2.5 py-1 rounded bg-[#0A0B0E] border border-gray-800 shrink-0 ml-2"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-green-400" />
                <span className="text-green-400 font-mono text-[10px]">Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span className="font-mono text-[10px]">Copy Code</span>
              </>
            )}
          </button>
        </div>

        <div className="p-4 bg-[#0A0B0E] font-mono text-xs text-gray-300 overflow-x-auto max-h-[460px] overflow-y-auto leading-relaxed border-b border-gray-800">
          <pre>
            <code>{pythonSdkFiles[selectedFile]}</code>
          </pre>
        </div>

        <div className="p-3 bg-[#16191F] flex items-center justify-between text-[11px] text-gray-500 font-mono">
          <span>Module: eval_core.{selectedFile.replace('.py', '')}</span>
          <span>Includes BLEU, ROUGE (1/2/L), METEOR, BERTScore &amp; Custom Engine</span>
        </div>
      </div>

      {/* Quick Integration Guide */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-[#0F1116] border border-gray-800 rounded p-4 space-y-2">
          <div className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase">
            <FileCode className="w-4 h-4 text-blue-400" />
            Standalone Python Execution
          </div>
          <p className="text-xs text-gray-500 leading-relaxed">
            All metric functions are written to run in zero-dependency pure Python 3.10+, or with optional scientific libraries (<code className="text-blue-400">nltk</code>, <code className="text-green-400">rouge-score</code>, <code className="text-amber-400">bert-score</code>) for maximum fidelity.
          </p>
          <div className="bg-[#0A0B0E] border border-gray-800 p-2.5 rounded font-mono text-[11px] text-gray-300">
            $ python3 eval_metrics.py
          </div>
        </div>

        <div className="bg-[#0F1116] border border-gray-800 rounded p-4 space-y-2">
          <div className="flex items-center gap-2 text-xs font-bold text-gray-300 uppercase">
            <FileSpreadsheet className="w-4 h-4 text-green-400" />
            CSV Data Pipeline
          </div>
          <p className="text-xs text-gray-500 leading-relaxed">
            Historical experiment outputs and evaluations across all models and metrics can be exported directly into pandas DataFrames or downstream ML pipelines.
          </p>
          <div className="flex items-center justify-between text-xs text-gray-400 pt-1">
            <span>Logged experiments: <strong className="text-white">{experiments.length}</strong></span>
            <button 
              onClick={downloadCSV}
              className="text-blue-400 hover:text-blue-300 font-bold uppercase text-[10px] flex items-center gap-1"
            >
              Export SpreadSheet <ArrowRight className="w-3 h-3" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
