import type { ReactNode } from 'react';

interface StatCardProps {
  label: string;
  value: string | number;
  helper?: string;
  icon: ReactNode;
  accent?: 'navy' | 'teal' | 'amber' | 'blue';
}

const ACCENT_BG = {
  navy: 'bg-slate-100 text-brand-navy',
  teal: 'bg-teal-50 text-brand-teal',
  amber: 'bg-amber-50 text-amber-700',
  blue: 'bg-sky-50 text-brand-blue',
};

export function StatCard({ label, value, helper, icon, accent = 'navy' }: StatCardProps) {
  return (
    <div className="group retina-card-hover rounded-card border border-surface-border bg-surface-card p-5 shadow-card transition-[transform,box-shadow,border-color,background-color] duration-[180ms] ease-out hover:-translate-y-0.5 hover:border-brand-blue/40 hover:shadow-elevated motion-reduce:transition-none motion-reduce:hover:translate-y-0">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">{label}</p>
          <p className="mt-2 text-2xl font-bold tracking-tight text-ink-primary tabular-nums">
            {value}
          </p>
          {helper && <p className="mt-1 text-xs text-ink-muted">{helper}</p>}
        </div>
        <div
          className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg transition-transform duration-[180ms] ease-out group-hover:scale-105 motion-reduce:transition-none motion-reduce:group-hover:scale-100 ${ACCENT_BG[accent]}`}
        >
          {icon}
        </div>
      </div>
    </div>
  );
}
