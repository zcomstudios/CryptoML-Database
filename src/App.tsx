/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Dashboard from './pages/Dashboard';
import DataImport from './pages/DataImport';
import Datasets from './pages/Datasets';
import ModelWorkbench from './pages/ModelWorkbench';
import { Dataset } from './types';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [datasets, setDatasets] = useState<Dataset[]>(() => {
    const saved = localStorage.getItem('cryptoml_datasets');
    if (saved) {
      try {
        return JSON.parse(saved);
      } catch (e) {
        return [];
      }
    }
    return [];
  });

  useEffect(() => {
    localStorage.setItem('cryptoml_datasets', JSON.stringify(datasets));
  }, [datasets]);

  const handleSaveDataset = (dataset: Dataset) => {
    setDatasets(prev => [dataset, ...prev]);
  };

  return (
    <div className="min-h-screen bg-[#0A0A0C] text-[#D1D1D1] flex font-sans selection:bg-emerald-500/30 selection:text-emerald-200">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />
      
      <main className="flex-1 max-h-screen overflow-y-auto">
        <header className="h-14 px-6 border-b border-[#1E1E22] flex items-center bg-[#0A0A0C] sticky top-0 backdrop-blur-md z-10">
          <div className="flex items-center space-x-2 text-xs font-mono uppercase tracking-widest">
            <span className="text-[#63636B]">Workspace</span>
            <span className="text-[#444448]">/</span>
            <span className="text-emerald-500 font-bold">{activeTab.replace('-', ' ')}</span>
          </div>
        </header>

        <div className="p-6">
          {activeTab === 'dashboard' && <Dashboard datasets={datasets} setActiveTab={setActiveTab} />}
          {activeTab === 'import' && <DataImport onSaveDataset={handleSaveDataset} />}
          {activeTab === 'datasets' && <Datasets datasets={datasets} setDatasets={setDatasets} />}
          {activeTab === 'model-workbench' && <ModelWorkbench datasets={datasets} />}
        </div>
      </main>
    </div>
  );
}
