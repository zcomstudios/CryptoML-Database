import { LayoutDashboard, Database, Download, Brain } from 'lucide-react';
import { cn } from '../lib/utils';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
}

const navItems = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'import', label: 'Data Import', icon: Download },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'model-workbench', label: 'Model Workbench', icon: Brain },
];

export default function Sidebar({ activeTab, setActiveTab }: SidebarProps) {
  return (
    <aside className="w-56 border-r border-[#1E1E22] bg-[#0A0A0C] flex flex-col h-screen shrink-0 relative z-20">
      <div className="p-6">
        <h1 className="text-xl font-bold text-emerald-500 tracking-tight">
          CryptoML
        </h1>
        <p className="text-[9px] uppercase tracking-[0.2em] text-[#63636B] mt-1 font-semibold">Workspace</p>
      </div>

      <nav className="flex-1 px-3 space-y-1">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={cn(
                "w-full flex items-center px-3 py-2 text-sm font-medium rounded-md transition-colors cursor-pointer text-left",
                isActive 
                  ? "bg-[#16161A] text-white border border-[#2A2A30]" 
                  : "text-[#63636B] hover:text-[#D1D1D1] hover:bg-[#16161A]/50 border border-transparent"
              )}
            >
              <Icon className={cn("mr-2 h-4 w-4", isActive ? "text-emerald-500" : "text-[#63636B]")} />
              {item.label}
            </button>
          );
        })}
      </nav>

      <div className="p-4 border-t border-[#1E1E22]">
        <div className="bg-[#111114] p-3 rounded-lg border border-[#1E1E22]">
          <p className="text-[9px] text-[#63636B] uppercase tracking-wider mb-2 font-mono">Status // Online</p>
          <div className="h-1 w-full bg-[#1E1E22] rounded-full overflow-hidden">
            <div className="h-full w-[42%] bg-emerald-500"></div>
          </div>
        </div>
      </div>
    </aside>
  );
}
