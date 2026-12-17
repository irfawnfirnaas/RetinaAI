import type { ReactNode } from 'react';

interface CardProps {
  children: ReactNode;
  className?: string;
  padding?: 'none' | 'sm' | 'md' | 'lg';
  interactive?: boolean;
}

const PADDING_MAP = {
  none: '',
  sm: 'p-4',
  md: 'p-5 sm:p-6',
  lg: 'p-6 sm:p-7',
};

export function Card({
  children,
  className = '',
  padding = 'md',
  interactive = false,
}: CardProps) {
  return (
    <div
      className={`rounded-card border border-surface-border bg-surface-card shadow-card ${
        interactive
          ? 'transition-[transform,box-shadow,border-color] duration-[180ms] ease-out hover:-translate-y-0.5 hover:border-brand-blue/35 hover:shadow-elevated motion-reduce:transition-none motion-reduce:hover:translate-y-0'
          : ''
      } ${PADDING_MAP[padding]} ${className}`}
    >
      {children}
    </div>
  );
}

interface CardHeaderProps {
  title: string;
  titleSuffix?: ReactNode;
  subtitle?: string;
  action?: ReactNode;
  className?: string;
}

export function CardHeader({
  title,
  titleSuffix,
  subtitle,
  action,
  className = '',
}: CardHeaderProps) {
  return (
    <div className={`flex flex-wrap items-start justify-between gap-3 ${className}`}>
      <div>
        <div className="flex items-center gap-1.5">
          <h2 className="text-base font-semibold text-ink-primary tracking-tight">{title}</h2>
          {titleSuffix}
        </div>
        {subtitle && <p className="mt-0.5 text-sm text-ink-muted">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}
