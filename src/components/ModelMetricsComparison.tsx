import React, { useState, useMemo } from 'react';
import { 
  Award, TrendingUp, TrendingDown, ArrowRight, BarChart2, 
  Trash2, Download, Zap, Target, Gauge, Sparkles, Check, 
  ArrowUpDown, Scale, Info, Layers
} from 'lucide-react';
import { 
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, 
  CartesianGrid, Legend, Cell, ReferenceLine
} from 'recharts';

export interface RunMetrics {
  mae: number;
  rmse: number;
  r2: number;
  mape: number;
  directionalAccuracy: number;
  maxError?: number;
}

export interface RunHistoryItem {
  id: string;
  name: string;
  timestamp: number;
  testResults: any[];
  metrics: RunMetrics;
  finalROI: number | null;
  hyperparams?: {
    epochs: number;
    batchSize: number;
    learningRate: number;
    optimizer: string;
    layers: string;
    lookback: number;
  };
}

interface ModelMetricsComparisonProps {
  runHistory: RunHistoryItem[];
  compareA: string;
  compareB: string;
  onSelectRunA: (id: string) => void;
  onSelectRunB: (id: string) => void;
  onDeleteRun: (id: string) => void;
  onClearHistory: () => void;
  onSeedBenchmark?: () => void;
}

export const ModelMetricsComparison: React.FC<ModelMetricsComparisonProps> = ({
  runHistory,
  compareA,
  compareB,
  onSelectRunA,
  onSelectRunB,
  onDeleteRun,
  onClearHistory,
  onSeedBenchmark,
}) => {
  const [chartMetric, setChartMetric] = useState<'errors' | 'r2' | 'trading'>('errors');
  const [sortBy, setSortBy] = useState<'r2' | 'rmse' | 'mae' | 'roi' | 'date'>('r2');
  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('desc');
  const [showInfo, setShowInfo] = useState(false);

  // Selected runs for direct comparison
  const runA = useMemo(() => runHistory.find(r => r.id === compareA) || runHistory[0] || null, [runHistory, compareA]);
  const runB = useMemo(() => {
    if (compareB) {
      const found = runHistory.find(r => r.id === compareB);
      if (found) return found;
    }
    // Default to second run if available and different from runA
    return runHistory.find(r => r.id !== runA?.id) || null;
  }, [runHistory, compareB, runA]);

  // Determine best performers across the entire run history
  const bests = useMemo(() => {
    if (runHistory.length === 0) return { rmseId: '', maeId: '', r2Id: '', roiId: '' };
    
    let bestRmse = runHistory[0];
    let bestMae = runHistory[0];
    let bestR2 = runHistory[0];
    let bestRoi = runHistory[0];

    runHistory.forEach(r => {
      if (r.metrics.rmse < bestRmse.metrics.rmse) bestRmse = r;
      if (r.metrics.mae < bestMae.metrics.mae) bestMae = r;
      if (r.metrics.r2 > bestR2.metrics.r2) bestR2 = r;
      if ((r.finalROI ?? -999) > (bestRoi.finalROI ?? -999)) bestRoi = r;
    });

    return {
      rmseId: bestRmse.id,
      maeId: bestMae.id,
      r2Id: bestR2.id,
      roiId: bestRoi.id,
    };
  }, [runHistory]);

  // Sorted runs for leaderboard table
  const sortedRuns = useMemo(() => {
    return [...runHistory].sort((a, b) => {
      let valA = 0;
      let valB = 0;
      switch (sortBy) {
        case 'r2':
          valA = a.metrics.r2;
          valB = b.metrics.r2;
          break;
        case 'rmse':
          valA = a.metrics.rmse;
          valB = b.metrics.rmse;
          break;
        case 'mae':
          valA = a.metrics.mae;
          valB = b.metrics.mae;
          break;
        case 'roi':
          valA = a.finalROI ?? -999;
          valB = b.finalROI ?? -999;
          break;
        case 'date':
          valA = a.timestamp;
          valB = b.timestamp;
          break;
      }
      return sortOrder === 'desc' ? valB - valA : valA - valB;
    });
  }, [runHistory, sortBy, sortOrder]);

  // Chart data formatting
  const chartData = useMemo(() => {
    return runHistory.map((run, idx) => ({
      name: run.name.length > 18 ? run.name.substring(0, 16) + '...' : run.name,
      fullName: run.name,
      id: run.id,
      rmse: Number(run.metrics.rmse.toFixed(2)),
      mae: Number(run.metrics.mae.toFixed(2)),
      r2: Number(run.metrics.r2.toFixed(4)),
      r2Pct: Number((run.metrics.r2 * 100).toFixed(1)),
      mape: Number(run.metrics.mape.toFixed(2)),
      accuracy: Number(run.metrics.directionalAccuracy.toFixed(1)),
      roi: Number((run.finalROI ?? 0).toFixed(2)),
      isRunA: run.id === runA?.id,
      isRunB: run.id === runB?.id,
    }));
  }, [runHistory, runA, runB]);

  // Export comparison data to JSON or CSV
  const exportComparison = (type: 'json' | 'csv') => {
    if (runHistory.length === 0) return;
    
    if (type === 'json') {
      const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(runHistory, null, 2));
      const downloadAnchor = document.createElement('a');
      downloadAnchor.setAttribute("href", dataStr);
      downloadAnchor.setAttribute("download", `model-comparison-metrics-${Date.now()}.json`);
      document.body.appendChild(downloadAnchor);
      downloadAnchor.click();
      downloadAnchor.remove();
    } else {
      const headers = ["Run Name", "Timestamp", "RMSE", "MAE", "R2", "MAPE_%", "Directional_Accuracy_%", "Simulated_ROI_%", "Optimizer", "Layers"];
      const rows = runHistory.map(r => [
        `"${r.name}"`,
        new Date(r.timestamp).toISOString(),
        r.metrics.rmse.toFixed(4),
        r.metrics.mae.toFixed(4),
        r.metrics.r2.toFixed(4),
        r.metrics.mape.toFixed(2),
        r.metrics.directionalAccuracy.toFixed(2),
        r.finalROI !== null ? r.finalROI.toFixed(2) : "0.00",
        r.hyperparams?.optimizer || "N/A",
        `"${r.hyperparams?.layers || 'N/A'}"`
      ]);
      const csvContent = "data:text/csv;charset=utf-8," + [headers.join(","), ...rows.map(e => e.join(","))].join("\n");
      const encodedUri = encodeURI(csvContent);
      const link = document.createElement("a");
      link.setAttribute("href", encodedUri);
      link.setAttribute("download", `model-comparative-metrics-${Date.now()}.csv`);
      document.body.appendChild(link);
      link.click();
      link.remove();
    }
  };

  const getR2BadgeColor = (r2: number) => {
    if (r2 >= 0.85) return 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30';
    if (r2 >= 0.70) return 'text-blue-400 bg-blue-500/10 border-blue-500/30';
    if (r2 >= 0.50) return 'text-amber-400 bg-amber-500/10 border-amber-500/30';
    return 'text-red-400 bg-red-500/10 border-red-500/30';
  };

  // Helper calculation for delta between runA and runB
  const calculateDelta = (valA: number, valB: number, lowerIsBetter = false) => {
    const diff = valA - valB;
    const pct = valB !== 0 ? (diff / Math.abs(valB)) * 100 : 0;
    const isImprovement = lowerIsBetter ? diff < 0 : diff > 0;
    return {
      diff,
      pct,
      isImprovement,
      formattedDiff: Math.abs(diff) < 0.01 ? diff.toFixed(4) : diff.toFixed(2),
      formattedPct: Math.abs(pct).toFixed(1) + '%'
    };
  };

  if (runHistory.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-16 px-4 bg-[#0A0A0C] border border-[#1E1E22] rounded-lg text-center font-mono">
        <div className="w-14 h-14 rounded-2xl bg-[#16161A] border border-[#2A2A30] flex items-center justify-center text-emerald-400 mb-4 shadow-lg">
          <Scale className="w-7 h-7" />
        </div>
        <h3 className="text-base font-bold text-white mb-2 uppercase tracking-wider">No Model Training Runs Recorded</h3>
        <p className="text-xs text-[#63636B] max-w-md mb-6 leading-relaxed">
          Train a model using the configuration controls on the left, or generate a baseline run to inspect comparative metrics like RMSE, MAE, R², MAPE, and Directional Hit Rate.
        </p>
        {onSeedBenchmark && (
          <button
            onClick={onSeedBenchmark}
            className="flex items-center px-4 py-2 bg-emerald-500 hover:bg-emerald-600 text-black font-bold text-xs uppercase tracking-widest rounded-md transition-all shadow-md active:scale-95"
          >
            <Sparkles className="w-4 h-4 mr-2" />
            Seed Reference Benchmark Runs
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="w-full space-y-4 font-mono text-xs">
      {/* TOP HEADER CONTROLS */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#0A0A0C] border border-[#1E1E22] rounded-lg p-3">
        <div className="flex items-center space-x-3">
          <div className="p-1.5 bg-[#16161A] border border-[#2A2A30] rounded text-emerald-400">
            <Scale className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h4 className="text-xs font-bold text-white uppercase tracking-wider">Comparative Model Evaluation</h4>
              <span className="px-2 py-0.5 rounded text-[9px] bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-bold">
                {runHistory.length} {runHistory.length === 1 ? 'Run' : 'Runs'} Saved
              </span>
            </div>
            <p className="text-[10px] text-[#63636B] font-sans">
              Rigorous statistical benchmarks: RMSE, MAE, R² (variance explained), MAPE, & Directional Accuracy
            </p>
          </div>
        </div>

        {/* ACTIONS */}
        <div className="flex items-center flex-wrap gap-2">
          <button
            onClick={() => setShowInfo(!showInfo)}
            className={`px-2.5 py-1 rounded text-[10px] uppercase font-bold border transition-colors flex items-center ${showInfo ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30' : 'bg-[#16161A] text-[#A1A1AA] border-[#2A2A30] hover:text-white'}`}
          >
            <Info className="w-3 h-3 mr-1" /> Metrics Guide
          </button>
          <div className="flex items-center space-x-1 bg-[#16161A] border border-[#2A2A30] rounded p-0.5">
            <button
              onClick={() => exportComparison('csv')}
              className="px-2 py-1 text-[9px] uppercase font-bold text-[#D1D1D1] hover:text-white hover:bg-[#1E1E22] rounded flex items-center"
              title="Export CSV"
            >
              <Download className="w-3 h-3 mr-1" /> CSV
            </button>
            <button
              onClick={() => exportComparison('json')}
              className="px-2 py-1 text-[9px] uppercase font-bold text-[#D1D1D1] hover:text-white hover:bg-[#1E1E22] rounded flex items-center"
              title="Export JSON"
            >
              JSON
            </button>
          </div>
          {onSeedBenchmark && (
            <button
              onClick={onSeedBenchmark}
              className="px-2.5 py-1 bg-[#16161A] hover:bg-[#1E1E22] border border-[#2A2A30] text-emerald-400 rounded text-[10px] uppercase font-bold transition-colors flex items-center"
              title="Add a benchmark baseline for quick comparison"
            >
              <Sparkles className="w-3 h-3 mr-1" /> + Benchmark
            </button>
          )}
          <button
            onClick={onClearHistory}
            className="px-2 py-1 bg-[#16161A] hover:bg-red-500/20 border border-[#2A2A30] hover:border-red-500/40 text-[#63636B] hover:text-red-400 rounded text-[10px] uppercase font-bold transition-colors flex items-center"
            title="Clear all runs"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* METRICS GUIDE CALLOUT (COLLAPSIBLE) */}
      {showInfo && (
        <div className="bg-[#111114] border border-emerald-500/20 rounded-lg p-3 text-[11px] grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="bg-[#0A0A0C] border border-[#1E1E22] p-2.5 rounded">
            <div className="font-bold text-purple-400 uppercase tracking-wider mb-1 flex items-center">
              <span className="w-2 h-2 rounded-full bg-purple-500 mr-1.5" />
              RMSE (Root Mean Square Error)
            </div>
            <p className="text-[#A1A1AA] text-[10px] leading-relaxed">
              Penalizes large outlier forecast errors heavily by squaring residuals before averaging. Lower values signify tighter price convergence on volatility spikes.
            </p>
          </div>
          <div className="bg-[#0A0A0C] border border-[#1E1E22] p-2.5 rounded">
            <div className="font-bold text-emerald-400 uppercase tracking-wider mb-1 flex items-center">
              <span className="w-2 h-2 rounded-full bg-emerald-500 mr-1.5" />
              MAE (Mean Absolute Error)
            </div>
            <p className="text-[#A1A1AA] text-[10px] leading-relaxed">
              The direct average dollar distance between predicted and actual close prices. Represents expected absolute forecast error per candle without outlier amplification.
            </p>
          </div>
          <div className="bg-[#0A0A0C] border border-[#1E1E22] p-2.5 rounded">
            <div className="font-bold text-blue-400 uppercase tracking-wider mb-1 flex items-center">
              <span className="w-2 h-2 rounded-full bg-blue-500 mr-1.5" />
              R² (Coefficient of Determination)
            </div>
            <p className="text-[#A1A1AA] text-[10px] leading-relaxed">
              Fraction of actual price variance explained by model inputs (0.0 to 1.0). R² = 1.0 is flawless tracking; R² &gt; 0.85 denotes high predictive regression power.
            </p>
          </div>
        </div>
      )}

      {/* SIDE-BY-SIDE HEAD-TO-HEAD COMPARISON (RUN A VS RUN B) */}
      {runA && (
        <div className="bg-[#0A0A0C] border border-[#1E1E22] rounded-lg p-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 mb-4 border-b border-[#1E1E22]">
            <div className="flex items-center space-x-2">
              <span className="text-[10px] uppercase tracking-wider text-[#63636B] font-bold">Head-to-Head Comparison:</span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {/* SELECT RUN A */}
              <div className="flex items-center space-x-1.5 bg-[#16161A] border border-blue-500/30 rounded px-2 py-1">
                <span className="w-2 h-2 rounded-full bg-blue-400" />
                <span className="text-[9px] uppercase font-bold text-blue-400">Run A:</span>
                <select
                  value={runA.id}
                  onChange={(e) => onSelectRunA(e.target.value)}
                  className="bg-transparent text-white text-[10px] outline-none cursor-pointer font-mono max-w-[150px] truncate"
                >
                  {runHistory.map(r => (
                    <option key={r.id} value={r.id} className="bg-[#111114] text-white">
                      {r.name}
                    </option>
                  ))}
                </select>
              </div>

              <span className="text-[#63636B] font-bold text-[10px]">VS</span>

              {/* SELECT RUN B */}
              <div className="flex items-center space-x-1.5 bg-[#16161A] border border-purple-500/30 rounded px-2 py-1">
                <span className="w-2 h-2 rounded-full bg-purple-400" />
                <span className="text-[9px] uppercase font-bold text-purple-400">Run B:</span>
                <select
                  value={runB?.id || ''}
                  onChange={(e) => onSelectRunB(e.target.value)}
                  className="bg-transparent text-white text-[10px] outline-none cursor-pointer font-mono max-w-[150px] truncate"
                >
                  <option value="" disabled className="bg-[#111114]">Select Run...</option>
                  {runHistory.map(r => (
                    <option key={r.id} value={r.id} className="bg-[#111114] text-white">
                      {r.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* HEAD-TO-HEAD METRIC CARDS */}
          {runB ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              
              {/* 1. RMSE CARD */}
              {(() => {
                const delta = calculateDelta(runA.metrics.rmse, runB.metrics.rmse, true);
                const winner = runA.metrics.rmse < runB.metrics.rmse ? 'A' : (runA.metrics.rmse > runB.metrics.rmse ? 'B' : 'Tie');
                return (
                  <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-3 relative overflow-hidden">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <span className="text-[10px] text-[#63636B] uppercase tracking-wider font-bold block">RMSE (Error Std Dev)</span>
                        <span className="text-[8px] text-[#63636B]">Lower is better</span>
                      </div>
                      <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold ${winner === 'A' ? 'bg-blue-500/20 text-blue-400 border border-blue-500/30' : (winner === 'B' ? 'bg-purple-500/20 text-purple-400 border border-purple-500/30' : 'bg-zinc-800 text-zinc-400')}`}>
                        {winner === 'Tie' ? 'Tie' : `Run ${winner} Wins`}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2 my-2">
                      <div className="bg-[#0A0A0C] border border-blue-500/20 rounded p-2">
                        <span className="text-[8px] text-blue-400 uppercase font-bold block">Run A</span>
                        <span className="text-sm font-bold text-white">${runA.metrics.rmse.toFixed(2)}</span>
                      </div>
                      <div className="bg-[#0A0A0C] border border-purple-500/20 rounded p-2">
                        <span className="text-[8px] text-purple-400 uppercase font-bold block">Run B</span>
                        <span className="text-sm font-bold text-white">${runB.metrics.rmse.toFixed(2)}</span>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-[10px] pt-1 border-t border-[#1E1E22]/60">
                      <span className="text-[#63636B]">Delta (A vs B):</span>
                      <span className={`font-bold flex items-center ${delta.isImprovement ? 'text-emerald-400' : 'text-red-400'}`}>
                        {delta.diff < 0 ? '-' : '+'}${Math.abs(delta.diff).toFixed(2)} ({delta.formattedPct})
                        {delta.isImprovement ? <TrendingDown className="w-3 h-3 ml-1" /> : <TrendingUp className="w-3 h-3 ml-1" />}
                      </span>
                    </div>
                  </div>
                );
              })()}

              {/* 2. MAE CARD */}
              {(() => {
                const delta = calculateDelta(runA.metrics.mae, runB.metrics.mae, true);
                const winner = runA.metrics.mae < runB.metrics.mae ? 'A' : (runA.metrics.mae > runB.metrics.mae ? 'B' : 'Tie');
                return (
                  <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-3 relative overflow-hidden">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <span className="text-[10px] text-[#63636B] uppercase tracking-wider font-bold block">MAE (Absolute Error)</span>
                        <span className="text-[8px] text-[#63636B]">Lower is better</span>
                      </div>
                      <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold ${winner === 'A' ? 'bg-blue-500/20 text-blue-400 border border-blue-500/30' : (winner === 'B' ? 'bg-purple-500/20 text-purple-400 border border-purple-500/30' : 'bg-zinc-800 text-zinc-400')}`}>
                        {winner === 'Tie' ? 'Tie' : `Run ${winner} Wins`}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2 my-2">
                      <div className="bg-[#0A0A0C] border border-blue-500/20 rounded p-2">
                        <span className="text-[8px] text-blue-400 uppercase font-bold block">Run A</span>
                        <span className="text-sm font-bold text-white">${runA.metrics.mae.toFixed(2)}</span>
                      </div>
                      <div className="bg-[#0A0A0C] border border-purple-500/20 rounded p-2">
                        <span className="text-[8px] text-purple-400 uppercase font-bold block">Run B</span>
                        <span className="text-sm font-bold text-white">${runB.metrics.mae.toFixed(2)}</span>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-[10px] pt-1 border-t border-[#1E1E22]/60">
                      <span className="text-[#63636B]">Delta (A vs B):</span>
                      <span className={`font-bold flex items-center ${delta.isImprovement ? 'text-emerald-400' : 'text-red-400'}`}>
                        {delta.diff < 0 ? '-' : '+'}${Math.abs(delta.diff).toFixed(2)} ({delta.formattedPct})
                        {delta.isImprovement ? <TrendingDown className="w-3 h-3 ml-1" /> : <TrendingUp className="w-3 h-3 ml-1" />}
                      </span>
                    </div>
                  </div>
                );
              })()}

              {/* 3. R-SQUARED CARD */}
              {(() => {
                const delta = calculateDelta(runA.metrics.r2, runB.metrics.r2, false);
                const winner = runA.metrics.r2 > runB.metrics.r2 ? 'A' : (runA.metrics.r2 < runB.metrics.r2 ? 'B' : 'Tie');
                return (
                  <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-3 relative overflow-hidden">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <span className="text-[10px] text-[#63636B] uppercase tracking-wider font-bold block">R² Variance Fit</span>
                        <span className="text-[8px] text-[#63636B]">Higher is better (Max: 1.0)</span>
                      </div>
                      <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold ${winner === 'A' ? 'bg-blue-500/20 text-blue-400 border border-blue-500/30' : (winner === 'B' ? 'bg-purple-500/20 text-purple-400 border border-purple-500/30' : 'bg-zinc-800 text-zinc-400')}`}>
                        {winner === 'Tie' ? 'Tie' : `Run ${winner} Wins`}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2 my-2">
                      <div className="bg-[#0A0A0C] border border-blue-500/20 rounded p-2">
                        <span className="text-[8px] text-blue-400 uppercase font-bold block">Run A</span>
                        <div className="flex items-baseline space-x-1">
                          <span className="text-sm font-bold text-white">{runA.metrics.r2.toFixed(4)}</span>
                          <span className="text-[9px] text-[#63636B]">({(runA.metrics.r2 * 100).toFixed(1)}%)</span>
                        </div>
                      </div>
                      <div className="bg-[#0A0A0C] border border-purple-500/20 rounded p-2">
                        <span className="text-[8px] text-purple-400 uppercase font-bold block">Run B</span>
                        <div className="flex items-baseline space-x-1">
                          <span className="text-sm font-bold text-white">{runB.metrics.r2.toFixed(4)}</span>
                          <span className="text-[9px] text-[#63636B]">({(runB.metrics.r2 * 100).toFixed(1)}%)</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-[10px] pt-1 border-t border-[#1E1E22]/60">
                      <span className="text-[#63636B]">Delta (A vs B):</span>
                      <span className={`font-bold flex items-center ${delta.isImprovement ? 'text-emerald-400' : 'text-red-400'}`}>
                        {delta.diff > 0 ? '+' : ''}{delta.diff.toFixed(4)} ({delta.diff > 0 ? '+' : ''}{delta.formattedPct})
                        {delta.isImprovement ? <TrendingUp className="w-3 h-3 ml-1" /> : <TrendingDown className="w-3 h-3 ml-1" />}
                      </span>
                    </div>
                  </div>
                );
              })()}

              {/* 4. MAPE (RELATIVE % ERROR) */}
              {(() => {
                const delta = calculateDelta(runA.metrics.mape, runB.metrics.mape, true);
                const winner = runA.metrics.mape < runB.metrics.mape ? 'A' : (runA.metrics.mape > runB.metrics.mape ? 'B' : 'Tie');
                return (
                  <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-3">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <span className="text-[10px] text-[#63636B] uppercase tracking-wider font-bold block">MAPE (% Error)</span>
                        <span className="text-[8px] text-[#63636B]">Mean relative deviation</span>
                      </div>
                      <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold ${winner === 'A' ? 'bg-blue-500/20 text-blue-400' : (winner === 'B' ? 'bg-purple-500/20 text-purple-400' : 'text-zinc-500')}`}>
                        {winner === 'Tie' ? 'Tie' : `Run ${winner}`}
                      </span>
                    </div>
                    <div className="flex justify-between items-center text-xs my-2">
                      <div>
                        <span className="text-[8px] text-blue-400 uppercase font-bold block">Run A</span>
                        <span className="font-bold text-white">{runA.metrics.mape.toFixed(2)}%</span>
                      </div>
                      <div className="text-right">
                        <span className="text-[8px] text-purple-400 uppercase font-bold block">Run B</span>
                        <span className="font-bold text-white">{runB.metrics.mape.toFixed(2)}%</span>
                      </div>
                    </div>
                    <div className="text-[9px] text-right font-bold text-[#A1A1AA]">
                      Δ {delta.diff < 0 ? '' : '+'}{delta.diff.toFixed(2)}%
                    </div>
                  </div>
                );
              })()}

              {/* 5. DIRECTIONAL ACCURACY */}
              {(() => {
                const delta = calculateDelta(runA.metrics.directionalAccuracy, runB.metrics.directionalAccuracy, false);
                const winner = runA.metrics.directionalAccuracy > runB.metrics.directionalAccuracy ? 'A' : (runA.metrics.directionalAccuracy < runB.metrics.directionalAccuracy ? 'B' : 'Tie');
                return (
                  <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-3">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <span className="text-[10px] text-[#63636B] uppercase tracking-wider font-bold block">Directional Hit Rate</span>
                        <span className="text-[8px] text-[#63636B]">Next-candle trend accuracy</span>
                      </div>
                      <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold ${winner === 'A' ? 'bg-blue-500/20 text-blue-400' : (winner === 'B' ? 'bg-purple-500/20 text-purple-400' : 'text-zinc-500')}`}>
                        {winner === 'Tie' ? 'Tie' : `Run ${winner}`}
                      </span>
                    </div>
                    <div className="flex justify-between items-center text-xs my-2">
                      <div>
                        <span className="text-[8px] text-blue-400 uppercase font-bold block">Run A</span>
                        <span className="font-bold text-white">{runA.metrics.directionalAccuracy.toFixed(1)}%</span>
                      </div>
                      <div className="text-right">
                        <span className="text-[8px] text-purple-400 uppercase font-bold block">Run B</span>
                        <span className="font-bold text-white">{runB.metrics.directionalAccuracy.toFixed(1)}%</span>
                      </div>
                    </div>
                    <div className="text-[9px] text-right font-bold text-[#A1A1AA]">
                      Δ {delta.diff > 0 ? '+' : ''}{delta.diff.toFixed(1)}%
                    </div>
                  </div>
                );
              })()}

              {/* 6. SIMULATED STRATEGY ROI */}
              {(() => {
                const roiA = runA.finalROI ?? 0;
                const roiB = runB.finalROI ?? 0;
                const delta = calculateDelta(roiA, roiB, false);
                const winner = roiA > roiB ? 'A' : (roiA < roiB ? 'B' : 'Tie');
                return (
                  <div className="bg-[#111114] border border-[#1E1E22] rounded-lg p-3">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <span className="text-[10px] text-[#63636B] uppercase tracking-wider font-bold block">Simulated ROI</span>
                        <span className="text-[8px] text-[#63636B]">Signal backtest on test split</span>
                      </div>
                      <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold ${winner === 'A' ? 'bg-blue-500/20 text-blue-400' : (winner === 'B' ? 'bg-purple-500/20 text-purple-400' : 'text-zinc-500')}`}>
                        {winner === 'Tie' ? 'Tie' : `Run ${winner}`}
                      </span>
                    </div>
                    <div className="flex justify-between items-center text-xs my-2">
                      <div>
                        <span className="text-[8px] text-blue-400 uppercase font-bold block">Run A</span>
                        <span className={`font-bold ${roiA >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                          {roiA > 0 ? '+' : ''}{roiA.toFixed(2)}%
                        </span>
                      </div>
                      <div className="text-right">
                        <span className="text-[8px] text-purple-400 uppercase font-bold block">Run B</span>
                        <span className={`font-bold ${roiB >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                          {roiB > 0 ? '+' : ''}{roiB.toFixed(2)}%
                        </span>
                      </div>
                    </div>
                    <div className="text-[9px] text-right font-bold text-[#A1A1AA]">
                      Δ {delta.diff > 0 ? '+' : ''}{delta.diff.toFixed(2)}%
                    </div>
                  </div>
                );
              })()}

            </div>
          ) : (
            <div className="text-center py-6 text-[#63636B] text-[11px]">
              Select a second run to unlock full head-to-head delta comparisons.
            </div>
          )}
        </div>
      )}

      {/* METRICS COMPARATIVE BAR CHART */}
      <div className="bg-[#0A0A0C] border border-[#1E1E22] rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center space-x-2">
            <BarChart2 className="w-4 h-4 text-emerald-400" />
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Multi-Run Metric Bar Comparison</h4>
          </div>

          {/* VIEW SWITCHER */}
          <div className="flex items-center bg-[#111114] border border-[#1E1E22] rounded p-0.5">
            <button
              onClick={() => setChartMetric('errors')}
              className={`px-2.5 py-1 text-[9px] uppercase font-bold rounded transition-colors ${chartMetric === 'errors' ? 'bg-[#1E1E22] text-amber-400 shadow-sm' : 'text-[#63636B] hover:text-[#D1D1D1]'}`}
            >
              RMSE & MAE (Error Distance)
            </button>
            <button
              onClick={() => setChartMetric('r2')}
              className={`px-2.5 py-1 text-[9px] uppercase font-bold rounded transition-colors ${chartMetric === 'r2' ? 'bg-[#1E1E22] text-blue-400 shadow-sm' : 'text-[#63636B] hover:text-[#D1D1D1]'}`}
            >
              R² Variance Score
            </button>
            <button
              onClick={() => setChartMetric('trading')}
              className={`px-2.5 py-1 text-[9px] uppercase font-bold rounded transition-colors ${chartMetric === 'trading' ? 'bg-[#1E1E22] text-emerald-400 shadow-sm' : 'text-[#63636B] hover:text-[#D1D1D1]'}`}
            >
              Hit Rate & ROI (%)
            </button>
          </div>
        </div>

        {/* CHART RENDER */}
        <div className="h-[240px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 25 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#ffffff" strokeOpacity={0.03} vertical={false} />
              <XAxis 
                dataKey="name" 
                stroke="#63636B" 
                fontSize={9} 
                tickLine={false} 
                interval={0}
                angle={-15}
                textAnchor="end"
              />
              <YAxis stroke="#63636B" fontSize={9} tickLine={false} axisLine={false} />
              <Tooltip 
                contentStyle={{ backgroundColor: '#111114', borderColor: '#2A2A30', color: '#fff', fontSize: '11px', borderRadius: '6px' }}
                cursor={{ fill: 'rgba(255,255,255,0.03)' }}
              />
              <Legend 
                verticalAlign="top" 
                height={28} 
                wrapperStyle={{ fontSize: '10px', textTransform: 'uppercase', fontFamily: 'monospace' }} 
              />

              {chartMetric === 'errors' && (
                <>
                  <Bar dataKey="rmse" name="RMSE ($) [Lower is better]" fill="#a855f7" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="mae" name="MAE ($) [Lower is better]" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                </>
              )}

              {chartMetric === 'r2' && (
                <>
                  <ReferenceLine y={0.85} stroke="#10b981" strokeDasharray="3 3" label={{ value: 'Target R² (0.85)', fill: '#10b981', fontSize: 9 }} />
                  <Bar dataKey="r2" name="R² Score (Max: 1.0) [Higher is better]" fill="#3b82f6" radius={[3, 3, 0, 0]}>
                    {chartData.map((entry, index) => (
                      <Cell 
                        key={`cell-${index}`} 
                        fill={entry.r2 >= 0.85 ? '#10b981' : (entry.r2 >= 0.70 ? '#3b82f6' : (entry.r2 >= 0.50 ? '#f59e0b' : '#ef4444'))} 
                      />
                    ))}
                  </Bar>
                </>
              )}

              {chartMetric === 'trading' && (
                <>
                  <Bar dataKey="accuracy" name="Hit Rate % (Directional)" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="roi" name="Simulated ROI %" fill="#10b981" radius={[3, 3, 0, 0]}>
                    {chartData.map((entry, index) => (
                      <Cell key={`cell-roi-${index}`} fill={entry.roi >= 0 ? '#10b981' : '#ef4444'} />
                    ))}
                  </Bar>
                </>
              )}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ALL RUNS LEADERBOARD TABLE */}
      <div className="bg-[#0A0A0C] border border-[#1E1E22] rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div className="flex items-center space-x-2">
            <Award className="w-4 h-4 text-amber-400" />
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Model Runs Comparative Leaderboard</h4>
          </div>

          {/* SORT CONTROLS */}
          <div className="flex items-center space-x-2 text-[10px]">
            <span className="text-[#63636B]">Sort By:</span>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as any)}
              className="bg-[#16161A] border border-[#2A2A30] text-white px-2 py-1 rounded outline-none cursor-pointer"
            >
              <option value="r2">R² Score (Explains Variance)</option>
              <option value="rmse">RMSE (Lowest Error)</option>
              <option value="mae">MAE (Lowest Error)</option>
              <option value="roi">Simulated ROI %</option>
              <option value="date">Training Timestamp</option>
            </select>
            <button
              onClick={() => setSortOrder(o => o === 'desc' ? 'asc' : 'desc')}
              className="p-1 bg-[#16161A] border border-[#2A2A30] text-[#D1D1D1] rounded hover:text-white"
              title="Toggle sort direction"
            >
              <ArrowUpDown className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* TABLE */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#1E1E22] text-[9px] uppercase tracking-wider text-[#63636B]">
                <th className="py-2 px-2 font-bold">Model Run</th>
                <th className="py-2 px-2 font-bold text-right">RMSE</th>
                <th className="py-2 px-2 font-bold text-right">MAE</th>
                <th className="py-2 px-2 font-bold text-right">R² Score</th>
                <th className="py-2 px-2 font-bold text-right">MAPE</th>
                <th className="py-2 px-2 font-bold text-right">Hit Rate</th>
                <th className="py-2 px-2 font-bold text-right">ROI</th>
                <th className="py-2 px-2 font-bold text-center">Compare</th>
                <th className="py-2 px-2 font-bold text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#16161A]">
              {sortedRuns.map((run, index) => {
                const isBestRmse = run.id === bests.rmseId;
                const isBestMae = run.id === bests.maeId;
                const isBestR2 = run.id === bests.r2Id;
                const isBestRoi = run.id === bests.roiId;
                const isCurrentA = run.id === runA?.id;
                const isCurrentB = run.id === runB?.id;

                return (
                  <tr 
                    key={run.id}
                    className={`hover:bg-[#111114]/80 transition-colors ${isCurrentA ? 'bg-blue-500/5' : isCurrentB ? 'bg-purple-500/5' : ''}`}
                  >
                    <td className="py-2.5 px-2">
                      <div className="flex items-center space-x-2">
                        <span className="text-[#63636B] text-[9px] font-bold">#{index + 1}</span>
                        <div>
                          <div className="text-white font-bold flex items-center space-x-1.5">
                            <span>{run.name}</span>
                            {isBestR2 && (
                              <span className="px-1.5 py-0.2 rounded text-[8px] bg-amber-500/20 text-amber-400 border border-amber-500/30 font-bold" title="Highest Variance Explained">
                                ★ Best R²
                              </span>
                            )}
                            {isBestRmse && (
                              <span className="px-1.5 py-0.2 rounded text-[8px] bg-purple-500/20 text-purple-400 border border-purple-500/30 font-bold" title="Lowest RMSE">
                                Min RMSE
                              </span>
                            )}
                          </div>
                          <div className="text-[9px] text-[#63636B] flex items-center space-x-2">
                            <span>{new Date(run.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
                            {run.hyperparams && (
                              <>
                                <span>•</span>
                                <span>{run.hyperparams.optimizer.toUpperCase()}</span>
                                <span>•</span>
                                <span>{run.hyperparams.epochs} epochs</span>
                              </>
                            )}
                          </div>
                        </div>
                      </div>
                    </td>

                    {/* RMSE */}
                    <td className="py-2.5 px-2 text-right">
                      <span className={`font-bold ${isBestRmse ? 'text-purple-400' : 'text-white'}`}>
                        ${run.metrics.rmse.toFixed(2)}
                      </span>
                    </td>

                    {/* MAE */}
                    <td className="py-2.5 px-2 text-right">
                      <span className={`font-bold ${isBestMae ? 'text-amber-400' : 'text-white'}`}>
                        ${run.metrics.mae.toFixed(2)}
                      </span>
                    </td>

                    {/* R-SQUARED */}
                    <td className="py-2.5 px-2 text-right">
                      <span className={`px-2 py-0.5 rounded font-bold border ${getR2BadgeColor(run.metrics.r2)}`}>
                        {run.metrics.r2.toFixed(4)}
                      </span>
                    </td>

                    {/* MAPE */}
                    <td className="py-2.5 px-2 text-right text-[#D1D1D1]">
                      {run.metrics.mape.toFixed(2)}%
                    </td>

                    {/* DIRECTIONAL ACCURACY */}
                    <td className="py-2.5 px-2 text-right text-cyan-400 font-bold">
                      {run.metrics.directionalAccuracy.toFixed(1)}%
                    </td>

                    {/* ROI */}
                    <td className="py-2.5 px-2 text-right">
                      <span className={`font-bold ${(run.finalROI ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                        {(run.finalROI ?? 0) > 0 ? '+' : ''}{(run.finalROI ?? 0).toFixed(2)}%
                      </span>
                    </td>

                    {/* COMPARE TOGGLES */}
                    <td className="py-2.5 px-2 text-center">
                      <div className="inline-flex items-center space-x-1">
                        <button
                          onClick={() => onSelectRunA(run.id)}
                          className={`px-1.5 py-0.5 text-[8px] font-bold rounded uppercase transition-colors ${isCurrentA ? 'bg-blue-500 text-black font-black' : 'bg-[#16161A] text-[#A1A1AA] hover:text-white'}`}
                        >
                          A
                        </button>
                        <button
                          onClick={() => onSelectRunB(run.id)}
                          className={`px-1.5 py-0.5 text-[8px] font-bold rounded uppercase transition-colors ${isCurrentB ? 'bg-purple-500 text-black font-black' : 'bg-[#16161A] text-[#A1A1AA] hover:text-white'}`}
                        >
                          B
                        </button>
                      </div>
                    </td>

                    {/* ACTIONS */}
                    <td className="py-2.5 px-2 text-right">
                      <button
                        onClick={() => onDeleteRun(run.id)}
                        className="text-[#63636B] hover:text-red-400 transition-colors p-1"
                        title="Delete run from history"
                      >
                        <Trash2 className="w-3.5 h-3.5 inline" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
