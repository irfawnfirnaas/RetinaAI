import { NavLink } from 'react-router-dom';
import {
  FileText,
  History,
  Info,
  LayoutDashboard,
  ScanEye,
  X,
} from 'lucide-react';
import { BrandLogo } from './BrandLogo';

export interface NavItem {
  label: string;
  to: string;
  icon: typeof LayoutDashboard;
}

export const APP_NAV_ITEMS: NavItem[] = [
  { label: 'Dashboard', to: '/dashboard', icon: LayoutDashboard },
  { label: 'New Screening', to: '/screenings/new', icon: ScanEye },
  { label: 'Screening History', to: '/history', icon: History },
  { label: 'Reports', to: '/reports', icon: FileText },
  { label: 'About RetinaAI', to: '/about', icon: Info },
];

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col bg-brand-navy text-slate-200">
      <div className="flex h-16 items-center justify-between border-b border-white/10 px-5">
        <BrandLogo to="/dashboard" inverted showSubtitle />
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1.5 text-slate-300 hover:bg-white/10 hover:text-white lg:hidden"
          aria-label="Close navigation menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav aria-label="Main navigation" className="flex-1 space-y-1 px-3 py-5">
        <p className="px-3 pb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Screening Workspace
        </p>
        {APP_NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              onClick={onCloseMobile}
              className={({ isActive }) =>
                `group relative flex items-center gap-3 rounded-control px-3 py-2.5 text-sm font-medium transition-colors duration-150 ease-out ${
                  isActive
                    ? 'bg-brand-blue text-white shadow-sm ring-1 ring-sky-300/30'
                    : 'text-slate-300 hover:bg-sky-400/15 hover:text-white'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <span
                    aria-hidden="true"
                    className={`absolute left-0 top-1/2 h-5 w-1 -translate-y-1/2 rounded-r-full transition-opacity duration-150 ${
                      isActive ? 'bg-brand-teal opacity-100' : 'bg-sky-300 opacity-0 group-hover:opacity-60'
                    }`}
                  />
                  <Icon
                    className={`h-4 w-4 shrink-0 transition-colors duration-150 ${
                      isActive
                        ? 'text-teal-300'
                        : 'text-slate-400 group-hover:text-sky-300'
                    }`}
                    aria-hidden="true"
                  />
                  <span>{item.label}</span>
                </>
              )}
            </NavLink>
          );
        })}
      </nav>

      <div className="border-t border-white/10 p-4">
        <div className="rounded-control bg-white/5 p-3 text-xs text-slate-300">
          <p className="font-semibold text-white">Research Prototype</p>
          <p className="mt-1 leading-relaxed text-slate-400">
            EfficientNet-B3 · U-Net · Grad-CAM. Outputs are for academic evaluation only.
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside className="no-print hidden w-64 shrink-0 lg:block">{navContent}</aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="no-print fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-slate-950/60 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 w-72 max-w-[85vw] shadow-elevated">{navContent}</div>
        </div>
      )}
    </>
  );
}
