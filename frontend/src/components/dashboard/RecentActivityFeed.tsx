import { Link } from 'react-router-dom';
import { AlertCircle, CheckCircle2, Clock, Loader2 } from 'lucide-react';
import type { ScreeningListItem } from '@/types/screening';
import { formatDateTime } from '@/utils/formatters';
import { Card, CardHeader } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';

export function RecentActivityFeed({ items }: { items: ScreeningListItem[] }) {
  return (
    <Card interactive>
      <CardHeader title="Recent Activity" subtitle="Chronological screening events" />

      {items.length === 0 ? (
        <EmptyState
          title="No Recent Activity"
          description="Screening pipeline events will appear here."
          className="mt-4 py-8"
        />
      ) : (
        <ul className="mt-5 space-y-4">
          {items.map((item) => {
            const Icon =
              item.status === 'completed'
                ? CheckCircle2
                : item.status === 'failed'
                  ? AlertCircle
                  : item.status === 'processing'
                    ? Loader2
                    : Clock;
            const iconStyle =
              item.status === 'completed'
                ? 'text-emerald-600 bg-emerald-50'
                : item.status === 'failed'
                  ? 'text-red-600 bg-red-50'
                  : item.status === 'processing'
                    ? 'text-sky-600 bg-sky-50'
                    : 'text-slate-600 bg-slate-100';

            return (
              <li
                key={item.screening_id}
                className="-mx-2.5 flex items-start gap-3 rounded-control px-2.5 py-2 transition-colors duration-150 hover:bg-sky-50/45"
              >
                <span
                  className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full ${iconStyle}`}
                >
                  <Icon
                    className={`h-4 w-4 ${item.status === 'processing' ? 'animate-spin' : ''}`}
                    aria-hidden="true"
                  />
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <Link
                      to={`/screenings/${item.screening_id}`}
                      className="truncate font-mono text-xs font-semibold text-brand-navy hover:underline"
                    >
                      {item.screening_id}
                    </Link>
                    <span className="shrink-0 text-[11px] text-ink-muted">
                      {formatDateTime(item.created_at)}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-ink-secondary">
                    {item.status === 'completed' && item.severity_label
                      ? `Completed grading: ${item.severity_label}`
                      : item.status === 'failed'
                        ? 'Processing failed or image ungradable'
                        : 'Screening pipeline in progress'}
                  </p>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
}
