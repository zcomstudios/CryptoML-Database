import { useState } from 'react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { format } from 'date-fns';
import { Loader2, Download, Table as TableIcon, FileJson, CheckCircle2 } from 'lucide-react';
import { fetchHistoricalData, exportToCSV, exportToJSON } from '../services/api';
import { Dataset, KlineData } from '../types';

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT', 'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT', 'LINKUSDT', 'MATICUSDT'];
const INTERVALS = ['1m', '5m', '15m', '30m', '1h', '4h', '1d', '1w'];

interface DataImportProps {
  onSaveDataset: (dataset: Dataset) => void;
}

export default function DataImport({ onSaveDataset }: DataImportProps) {
  const [symbol, setSymbol] = useState(SYMBOLS[0]);
  const [interval, setInterval] = useState('1d');
  const [startTime, setStartTime] = useState(() => {
    const d = new Date();
    d.setMonth(d.getMonth() - 1); // Default to last 1 month
    return d.toISOString().split('T')[0];
  });
  const [endTime, setEndTime] = useState(() => new Date().toISOString().split('T')[0]);
  
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<KlineData[] | null>(null);
  const [datasetName, setDatasetName] = useState('');
  const [saved, setSaved] = useState(false);

  const handleFetch = async () => {
    setLoading(true);
    setError(null);
    setSaved(false);
    setData(null);

    const startMs = new Date(startTime).getTime();
    const endMs = new Date(endTime).getTime();

    if (startMs >= endMs) {
      setError('Start time must be before end time');
      setLoading(false);
      return;
    }

    try {
      const result = await fetchHistoricalData(symbol, interval, startMs, endMs);
      setData(result);
      setDatasetName(`${symbol}_${interval}_${new Date().toISOString().split('T')[0]}`);
    } catch (err: any) {
      setError(err?.response?.data?.msg || err.message || 'Failed to fetch data');
    } finally {
      setLoading(false);
    }
  };

  const handleSave = () => {
    if (!data) return;
    
    const newDataset: Dataset = {
      id: crypto.randomUUID(),
      name: datasetName,
      createdAt: Date.now(),
      config: {
        symbol,
        interval,
        startDate: startTime,
        endDate: endTime
      },
      data,
      rowCount: data.length
    };
    
    onSaveDataset(newDataset);
    setSaved(true);
  };

  const chartData = data?.map(d => ({
    date: format(new Date(d.time), interval.includes('d') || interval.includes('w') ? 'MMM dd, yyyy' : 'MMM dd, HH:mm'),
    price: d.close,
    volume: d.volume
  }));

  return (
    <div className="w-full px-2 space-y-4">
      <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-6">
        <h2 className="text-lg font-bold text-white mb-4">Import Configuration</h2>
        
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-4">
          <div>
            <label className="block text-[10px] uppercase font-mono tracking-widest text-[#63636B] mb-1">Symbol Pairing</label>
            <select 
              value={symbol} 
              onChange={e => setSymbol(e.target.value)}
              className="w-full bg-[#0A0A0C] border border-[#1E1E22] rounded-md px-3 py-2 text-sm text-white focus:ring-1 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition-colors"
            >
              {SYMBOLS.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
          <div>
            <label className="block text-[10px] uppercase font-mono tracking-widest text-[#63636B] mb-1">Time Interval</label>
            <select 
              value={interval} 
              onChange={e => setInterval(e.target.value)}
              className="w-full bg-[#0A0A0C] border border-[#1E1E22] rounded-md px-3 py-2 text-sm text-white focus:ring-1 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition-colors"
            >
              {INTERVALS.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
          <div>
            <label className="block text-[10px] uppercase font-mono tracking-widest text-[#63636B] mb-1">Start Date</label>
            <input 
              type="date" 
              value={startTime}
              onChange={e => setStartTime(e.target.value)}
              className="w-full bg-[#0A0A0C] border border-[#1E1E22] rounded-md px-3 py-2 text-sm text-white focus:ring-1 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition-colors [color-scheme:dark]"
            />
          </div>
          <div>
            <label className="block text-[10px] uppercase font-mono tracking-widest text-[#63636B] mb-1">End Date</label>
            <input 
              type="date"
              value={endTime}
              onChange={e => setEndTime(e.target.value)}
              className="w-full bg-[#0A0A0C] border border-[#1E1E22] rounded-md px-3 py-2 text-sm text-white focus:ring-1 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition-colors [color-scheme:dark]"
            />
          </div>
        </div>

        <div className="mb-4">
           <label className="block text-[10px] uppercase font-mono tracking-widest text-[#63636B] mb-2">Automated Feature Engineering</label>
           <div className="flex gap-4">
              <label className="flex items-center space-x-2 text-xs text-[#a0a0a5] cursor-pointer">
                 <input type="checkbox" className="form-checkbox bg-[#0A0A0C] border-[#1E1E22] rounded text-emerald-500 focus:ring-0" defaultChecked />
                 <span>Calculate Moving Averages (SMA, EMA)</span>
              </label>
              <label className="flex items-center space-x-2 text-xs text-[#a0a0a5] cursor-pointer">
                 <input type="checkbox" className="form-checkbox bg-[#0A0A0C] border-[#1E1E22] rounded text-emerald-500 focus:ring-0" defaultChecked />
                 <span>Relative Strength Index (RSI)</span>
              </label>
              <label className="flex items-center space-x-2 text-xs text-[#a0a0a5] cursor-pointer">
                 <input type="checkbox" className="form-checkbox bg-[#0A0A0C] border-[#1E1E22] rounded text-emerald-500 focus:ring-0" defaultChecked />
                 <span>MACD Oscillator</span>
              </label>
           </div>
        </div>

        <div className="flex items-center justify-between pt-4 border-t border-[#1E1E22]">
          <p className="text-[10px] text-[#63636B] font-mono">Maximum 1000 data points per request via public API.</p>
          <button 
            onClick={handleFetch}
            disabled={loading}
            className="bg-emerald-600 hover:bg-emerald-500 disabled:bg-emerald-900/50 disabled:text-emerald-500/50 text-black px-4 py-1.5 rounded-sm text-xs font-mono transition-all flex items-center cursor-pointer uppercase tracking-wider"
          >
            {loading ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Download className="w-4 h-4 mr-2" />}
            Fetch Dataset
          </button>
        </div>
        
        {error && (
          <div className="mt-4 p-3 bg-red-900/20 border border-red-500/30 rounded-md text-red-400 text-xs font-mono">
            {error}
          </div>
        )}
      </div>

      {data && (
        <div className="space-y-4">
          <div className="bg-[#111114] border border-[#1E1E22] rounded-lg overflow-hidden">
            <div className="p-4 border-b border-[#1E1E22] flex items-center justify-between bg-[#16161A]">
              <div>
                <h3 className="text-sm font-bold text-white flex items-center gap-3">
                  Dataset Preview: {symbol}
                  <span className="text-[10px] font-mono bg-emerald-500/10 text-emerald-500 px-2 py-0.5 rounded border border-emerald-500/20 uppercase tracking-wider">{data.length} records</span>
                </h3>
              </div>
              
              <div className="flex items-center gap-3">
                <input 
                  type="text" 
                  value={datasetName}
                  onChange={e => setDatasetName(e.target.value)}
                  placeholder="Dataset Name"
                  className="bg-[#0A0A0C] border border-[#1E1E22] rounded-md px-3 py-1.5 text-xs text-white focus:ring-1 focus:ring-emerald-500 outline-none w-48 font-mono transition-colors"
                />
                <button 
                  onClick={handleSave}
                  disabled={saved}
                  className="bg-emerald-600 hover:bg-emerald-500 disabled:bg-[#1E1E22] disabled:text-[#63636B] text-black px-4 py-1.5 rounded-sm text-[10px] font-mono transition-all flex items-center cursor-pointer uppercase tracking-wider"
                >
                  {saved ? <CheckCircle2 className="w-3 h-3 mr-1" /> : null}
                  {saved ? 'Saved' : 'Store Locally'}
                </button>
              </div>
            </div>

            <div className="p-4">
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={chartData} margin={{ top: 10, right: 0, left: 0, bottom: 0 }}>
                    <defs>
                      <linearGradient id="colorPrice" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#10b981" stopOpacity={0.3}/>
                        <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E1E22" vertical={false} />
                    <XAxis 
                      dataKey="date" 
                      stroke="#63636B" 
                      fontSize={9}
                      fontFamily="monospace"
                      tickLine={false}
                      minTickGap={30}
                    />
                    <YAxis 
                      stroke="#63636B" 
                      fontSize={9}
                      fontFamily="monospace"
                      tickLine={false}
                      axisLine={false}
                      tickFormatter={(value) => `$${value.toLocaleString()}`}
                      domain={['auto', 'auto']}
                    />
                    <Tooltip 
                      contentStyle={{ backgroundColor: '#111114', borderColor: '#2A2A30', color: '#fff', borderRadius: '0.25rem', fontSize: '10px' }}
                      itemStyle={{ color: '#10b981', fontFamily: 'monospace' }}
                      labelStyle={{ color: '#63636B' }}
                    />
                    <Area 
                      type="monotone" 
                      dataKey="price" 
                      stroke="#10b981" 
                      strokeWidth={1}
                      fillOpacity={1} 
                      fill="url(#colorPrice)" 
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
             <button
                onClick={() => exportToCSV(data, `${datasetName}.csv`)}
                className="bg-[#16161A] border border-[#2A2A30] hover:border-emerald-500/50 p-4 rounded-lg flex items-center transition-all cursor-pointer group"
             >
                <div className="bg-[#0A0A0C] border border-[#1E1E22] p-3 rounded-md text-[#A0A0A5] group-hover:bg-emerald-500/10 group-hover:text-emerald-400 group-hover:border-emerald-500/30 transition-colors mr-4">
                  <TableIcon className="w-5 h-5" />
                </div>
                <div className="text-left flex-1 border-l border-[#1E1E22] pl-4">
                  <h4 className="text-xs font-mono font-bold text-white uppercase tracking-widest mb-1">Export as CSV</h4>
                  <p className="text-[10px] text-[#63636B]">Download formatted flat file for ML training (Pandas, Scikit-learn).</p>
                </div>
             </button>

             <button
                onClick={() => exportToJSON(data, `${datasetName}.json`)}
                className="bg-[#16161A] border border-[#2A2A30] hover:border-emerald-500/50 p-4 rounded-lg flex items-center transition-all cursor-pointer group"
             >
                <div className="bg-[#0A0A0C] border border-[#1E1E22] p-3 rounded-md text-[#A0A0A5] group-hover:bg-emerald-500/10 group-hover:text-emerald-400 group-hover:border-emerald-500/30 transition-colors mr-4">
                  <FileJson className="w-5 h-5" />
                </div>
                <div className="text-left flex-1 border-l border-[#1E1E22] pl-4">
                  <h4 className="text-xs font-mono font-bold text-white uppercase tracking-widest mb-1">Export as JSON</h4>
                  <p className="text-[10px] text-[#63636B]">Download raw JSON array (TensorFlow.js, PyTorch).</p>
                </div>
             </button>
          </div>
        </div>
      )}
    </div>
  );
}
