import type { ReactNode } from 'react';
import { AlertTriangle, CheckCircle2, Info, XCircle } from 'lucide-react';

type AlertTone = 'info' | 'warning' | 'error' | 'success';

interface AlertBannerProps {
  tone?: AlertTone;
  title?: string;
  children: ReactNode;
  action?: ReactNode;
  className?: string;
}

const STYLES: Record<AlertTone, { wrapper: string; iconColor: string; Icon: typeof Info }> = {
  info: {
    wrapper: 'border-sky-200 bg-sky-50/70 text-sky-950',
    iconColor: 'text-sky-700',
    Icon: Info,
  },
  warning: {
    wrapper: 'border-amber-200 bg-amber-50/80 text-amber-950',
    iconColor: 'text-amber-700',
    Icon: AlertTriangle,
  },
  error: {
    wrapper: 'border-red-200 bg-red-50/80 text-red-950',
    iconColor: 'text-red-700',
    Icon: XCircle,
  },
  success: {
    wrapper: 'border-emerald-200 bg-emerald-50/80 text-emerald-950',
    iconColor: 'text-emerald-700',
    Icon: CheckCircle2,
  },
};

export function AlertBanner({
  tone = 'info',
  title,
  children,
  action,
  className = '',
}: AlertBannerProps) {
  const { wrapper, iconColor, Icon } = STYLES[tone];
  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={`flex flex-col gap-3 rounded-card border p-4 sm:flex-row sm:items-start sm:justify-between ${wrapper} ${className}`}
    >
      <div className="flex items-start gap-3">
        <Icon className={`mt-0.5 h-5 w-5 shrink-0 ${iconColor}`} aria-hidden="true" />
        <div className="text-sm leading-relaxed">
          {title && <p className="font-semibold">{title}</p>}
          <div className={title ? 'mt-0.5 opacity-95' : ''}>{children}</div>
        </div>
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}
