import React from 'react';
import { Database, FileJson, Table, Trash2 } from 'lucide-react';
import { Dataset } from '../types';
import { exportToCSV, exportToJSON } from '../services/api';

interface DatasetsProps {
  datasets: Dataset[];
  setDatasets: React.Dispatch<React.SetStateAction<Dataset[]>>;
}

export default function Datasets({ datasets, setDatasets }: DatasetsProps) {
  
  const handleDelete = (id: string) => {
    setDatasets(prev => prev.filter(d => d.id !== id));
  };

  return (
    <div className="w-full px-2 space-y-4">
      <div className="flex items-center justify-between mb-2">
        <h2 className="text-xl font-bold text-white tracking-tight">Saved Datasets</h2>
      </div>

      {datasets.length === 0 ? (
        <div className="bg-[#111114] border border-[#1E1E22] border-dashed rounded-lg p-10 text-center text-[#63636B]">
          <Database className="w-8 h-8 mx-auto mb-3 opacity-50" />
          <p className="font-mono text-xs">No datasets available.</p>
          <p className="text-[9px] mt-1 uppercase font-mono tracking-widest">Import new data to start building your dataset library.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {datasets.map(dataset => (
            <div key={dataset.id} className="bg-[#111114] border border-[#1E1E22] rounded-lg overflow-hidden flex flex-col group transition-colors hover:border-[#2A2A30]">
              <div className="p-4 border-b border-[#1E1E22]">
                <div className="flex items-start justify-between">
                  <h3 className="font-bold text-white text-md truncate pr-2" title={dataset.name}>
                    {dataset.name}
                  </h3>
                  <button 
                    onClick={() => handleDelete(dataset.id)}
                    className="text-[#63636B] hover:text-red-500 transition-colors p-1"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
                <div className="flex flex-wrap gap-2 mt-3">
                  <span className="px-2 py-0.5 bg-emerald-500/10 border border-emerald-500/20 rounded font-mono text-[9px] uppercase text-emerald-500 tracking-wider">
                    {dataset.config.symbol}
                  </span>
                  <span className="px-2 py-0.5 bg-[#0A0A0C] border border-[#1E1E22] rounded font-mono text-[9px] uppercase text-[#63636B] tracking-wider">
                    {dataset.config.interval}
                  </span>
                  <span className="px-2 py-0.5 bg-[#0A0A0C] border border-[#1E1E22] rounded font-mono text-[9px] uppercase text-[#63636B] tracking-wider">
                    {dataset.rowCount.toLocaleString()} rows
                  </span>
                </div>
              </div>
              <div className="p-4 flex-1 text-xs text-[#63636B] font-mono space-y-2 bg-[#0A0A0C]/50">
                <div className="flex justify-between items-center">
                  <span className="uppercase text-[9px] tracking-widest">Start Date</span>
                  <span className="text-[#D1D1D1]">{dataset.config.startDate}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="uppercase text-[9px] tracking-widest">End Date</span>
                  <span className="text-[#D1D1D1]">{dataset.config.endDate}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="uppercase text-[9px] tracking-widest">Imported On</span>
                  <span className="text-emerald-500">{new Date(dataset.createdAt).toLocaleDateString()}</span>
                </div>
              </div>
              
              <div className="p-3 bg-[#16161A] border-t border-[#1E1E22] grid grid-cols-2 gap-2">
                <button 
                  onClick={() => exportToCSV(dataset.data, `${dataset.name}.csv`)}
                  className="flex items-center justify-center space-x-2 bg-[#0A0A0C] hover:bg-[#1E1E22] border border-[#2A2A30] text-[#D1D1D1] py-1.5 rounded-md text-[10px] uppercase font-mono font-bold tracking-widest transition-colors cursor-pointer"
                >
                  <Table className="w-3 h-3" />
                  <span>CSV</span>
                </button>
                <button 
                   onClick={() => exportToJSON(dataset.data, `${dataset.name}.json`)}
                  className="flex items-center justify-center space-x-2 bg-[#0A0A0C] hover:bg-[#1E1E22] border border-[#2A2A30] text-[#D1D1D1] py-1.5 rounded-md text-[10px] uppercase font-mono font-bold tracking-widest transition-colors cursor-pointer"
                >
                  <FileJson className="w-3 h-3" />
                  <span>JSON</span>
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
