import { Activity, Clock, Database } from 'lucide-react';
import { Dataset } from '../types';

interface DashboardProps {
  datasets: Dataset[];
  setActiveTab: (tab: string) => void;
}

export default function Dashboard({ datasets, setActiveTab }: DashboardProps) {
  const totalRows = datasets.reduce((sum, d) => sum + d.rowCount, 0);

  return (
    <div className="w-full px-2 space-y-4">
      <div className="flex items-center justify-between mb-2">
        <h2 className="text-xl font-bold text-white tracking-tight">Overview</h2>
        <button 
          onClick={() => setActiveTab('import')}
          className="bg-emerald-600 hover:bg-emerald-500 text-black px-4 py-1.5 rounded-sm text-xs font-mono uppercase tracking-widest transition-all cursor-pointer"
        >
          New Dataset
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-5">
          <div className="flex items-center space-x-3 mb-2">
            <div className="p-2 bg-emerald-500/10 text-emerald-500 rounded-md">
              <Database className="w-4 h-4" />
            </div>
            <h3 className="text-[10px] text-[#63636B] uppercase font-mono tracking-widest">Total Datasets</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1 font-mono">{datasets.length}</p>
        </div>

        <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-5">
          <div className="flex items-center space-x-3 mb-2">
            <div className="p-2 bg-[#1E1E22] text-emerald-500 rounded-md">
              <Activity className="w-4 h-4" />
            </div>
            <h3 className="text-[10px] text-[#63636B] uppercase font-mono tracking-widest">Total Datapoints</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1 font-mono">{totalRows.toLocaleString()}</p>
        </div>

        <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-5">
          <div className="flex items-center space-x-3 mb-2">
            <div className="p-2 bg-emerald-500/10 text-emerald-500 rounded-md">
              <Clock className="w-4 h-4" />
            </div>
            <h3 className="text-[10px] text-[#63636B] uppercase font-mono tracking-widest">Latest Import</h3>
          </div>
          <p className="text-xl font-mono text-white mt-2">
            {datasets.length > 0 
              ? new Date(datasets[0].createdAt).toLocaleDateString() 
              : 'None'}
          </p>
        </div>
      </div>

      <div className="mt-8">
        <h3 className="text-sm font-bold text-[#63636B] uppercase tracking-widest mb-3">Recent Datasets</h3>
        {datasets.length === 0 ? (
          <div className="bg-[#111114] border border-[#1E1E22] border-dashed rounded-lg p-10 text-center text-[#63636B]">
            <Database className="w-8 h-8 mx-auto mb-3 opacity-50" />
            <p className="font-mono text-xs">No datasets imported yet.</p>
            <p className="text-[9px] mt-1 uppercase font-mono tracking-widest">Go to Data Import to create your first dataset.</p>
          </div>
        ) : (
          <div className="bg-[#111114] border border-[#1E1E22] rounded-lg overflow-hidden">
            <table className="w-full text-sm text-left">
              <thead className="bg-[#16161A] border-b border-[#1E1E22] text-[#63636B] text-[9px] uppercase font-mono tracking-widest">
                <tr>
                  <th className="px-5 py-3 font-medium">Dataset Name</th>
                  <th className="px-5 py-3 font-medium">Symbol</th>
                  <th className="px-5 py-3 font-medium">Interval</th>
                  <th className="px-5 py-3 font-medium">Rows</th>
                  <th className="px-5 py-3 font-medium text-right">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E1E22]">
                {datasets.slice(0, 5).map(dataset => (
                  <tr key={dataset.id} className="hover:bg-[#16161A] transition-colors">
                    <td className="px-5 py-3 font-medium text-white text-xs">{dataset.name}</td>
                    <td className="px-5 py-3 text-[#D1D1D1] font-mono text-xs">{dataset.config.symbol}</td>
                    <td className="px-5 py-3 text-[#D1D1D1] font-mono text-xs">{dataset.config.interval}</td>
                    <td className="px-5 py-3 text-[#D1D1D1] font-mono text-xs">{dataset.rowCount.toLocaleString()}</td>
                    <td className="px-5 py-3 text-[#63636B] font-mono text-xs text-right">
                      {new Date(dataset.createdAt).toLocaleDateString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {datasets.length > 5 && (
              <div className="bg-[#0A0A0C] px-5 py-3 border-t border-[#1E1E22] text-center">
                <button 
                  onClick={() => setActiveTab('datasets')}
                  className="text-[10px] text-emerald-500 hover:text-emerald-400 font-mono tracking-widest uppercase"
                >
                  [ View all datasets ]
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
