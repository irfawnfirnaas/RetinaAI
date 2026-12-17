import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import type { ScreeningListItem } from '@/types/screening';
import { DR_GRADE_METADATA } from '@/utils/drMetadata';
import { formatDateTime } from '@/utils/formatters';
import { Badge } from '@/components/common/Badge';
import { Card, CardHeader } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';
import { ProcessingStatusPill } from '@/components/common/StatusPill';

interface RecentScreeningsTableProps {
  items: ScreeningListItem[];
}

export function RecentScreeningsTable({ items }: RecentScreeningsTableProps) {
  return (
    <Card interactive padding="none" className="overflow-hidden">
      <div className="p-5 sm:p-6 pb-4">
        <CardHeader
          title="Recent Screenings"
          subtitle="Latest retinal fundus submissions and processing status"
          action={
            <Link
              to="/history"
              className="inline-flex items-center gap-1 text-xs font-semibold text-brand-blue hover:underline"
            >
              <span>View all</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          }
        />
      </div>

      {items.length === 0 ? (
        <div className="px-6 pb-6">
          <EmptyState
            title="No Screenings Recorded"
            description="Upload a retinal fundus image to start a new screening record."
          />
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-y border-surface-border bg-surface-subtle text-xs font-semibold uppercase tracking-wider text-ink-muted">
                <th className="px-5 py-3">Screening ID</th>
                <th className="px-5 py-3">Date</th>
                <th className="px-5 py-3">Severity Grade</th>
                <th className="px-5 py-3">Status</th>
                <th className="px-5 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-surface-border">
              {items.map((item) => {
                const gradeMeta =
                  item.predicted_grade !== null ? DR_GRADE_METADATA[item.predicted_grade] : null;
                return (
                  <tr
                    key={item.screening_id}
                    className="group/row transition-colors duration-150 hover:bg-sky-50/55"
                  >
                    <td className="px-5 py-3.5 font-mono text-xs font-medium text-brand-navy">
                      {item.screening_id}
                    </td>
                    <td className="px-5 py-3.5 text-xs text-ink-muted whitespace-nowrap">
                      {formatDateTime(item.created_at)}
                    </td>
                    <td className="px-5 py-3.5">
                      {gradeMeta ? (
                        <Badge tone={gradeMeta.badgeTone}>{gradeMeta.shortLabel}</Badge>
                      ) : (
                        <span className="text-xs text-ink-muted">Unavailable</span>
                      )}
                    </td>
                    <td className="px-5 py-3.5">
                      <ProcessingStatusPill status={item.status} />
                    </td>
                    <td className="px-5 py-3.5 text-right">
                      <Link
                        to={`/screenings/${item.screening_id}`}
                        className="inline-flex items-center gap-1 text-xs font-semibold text-brand-blue transition-colors duration-150 hover:text-brand-navy"
                      >
                        <span>Inspect</span>
                        <ArrowRight
                          className="h-3.5 w-3.5 transition-transform duration-150 group-hover/row:translate-x-0.5 motion-reduce:transform-none"
                          aria-hidden="true"
                        />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
