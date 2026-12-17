import { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  FileText,
  Search,
} from 'lucide-react';
import type { DRGrade, ProcessingStatus } from '@/types/screening';
import { useScreeningsList } from '@/hooks/useScreeningsList';
import { DR_GRADE_METADATA } from '@/utils/drMetadata';
import { formatDateTime } from '@/utils/formatters';
import { PageHeader } from '@/components/layout/PageHeader';
import { AlertBanner } from '@/components/common/AlertBanner';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { Card } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';
import { CardSkeleton } from '@/components/common/LoadingSkeleton';
import { ProcessingStatusPill } from '@/components/common/StatusPill';

const PAGE_SIZE = 5;

export function ScreeningHistoryPage() {
  const [search, setSearch] = useState('');
  const [gradeFilter, setGradeFilter] = useState<DRGrade | 'all'>('all');
  const [statusFilter, setStatusFilter] = useState<ProcessingStatus | 'all'>('all');
  const [page, setPage] = useState(1);

  const { data, isLoading, isError, error } = useScreeningsList({
    page,
    page_size: PAGE_SIZE,
    search,
    grade: gradeFilter,
    status: statusFilter,
  });

  const handleSearchChange = (value: string) => {
    setSearch(value);
    setPage(1);
  };

  const handleGradeChange = (value: string) => {
    setGradeFilter(value === 'all' ? 'all' : (Number(value) as DRGrade));
    setPage(1);
  };

  const handleStatusChange = (value: string) => {
    setStatusFilter(value as ProcessingStatus | 'all');
    setPage(1);
  };

  const clearFilters = () => {
    setSearch('');
    setGradeFilter('all');
    setStatusFilter('all');
    setPage(1);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Screening History"
        description="Search, filter, and inspect historical diabetic retinopathy screening records."
        actions={
          <Link to="/screenings/new">
            <Button size="sm">New Screening</Button>
          </Link>
        }
      />

      {/* Search & Filters */}
      <Card padding="sm">
        <div className="grid gap-3 md:grid-cols-12">
          <div className="relative md:col-span-6">
            <label htmlFor="history-search" className="sr-only">
              Search by screening ID or filename
            </label>
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted"
              aria-hidden="true"
            />
            <input
              id="history-search"
              type="search"
              value={search}
              onChange={(e) => handleSearchChange(e.target.value)}
              placeholder="Search Screening ID or file…"
              className="h-10 w-full rounded-control border border-surface-border bg-white pl-9 pr-3 text-sm text-ink-primary placeholder:text-ink-muted focus:border-brand-blue focus:outline-none"
            />
          </div>

          <div className="md:col-span-3">
            <label htmlFor="history-grade-filter" className="sr-only">
              Filter by severity grade
            </label>
            <select
              id="history-grade-filter"
              value={gradeFilter === 'all' ? 'all' : String(gradeFilter)}
              onChange={(e) => handleGradeChange(e.target.value)}
              className="h-10 w-full rounded-control border border-surface-border bg-white px-3 text-sm text-ink-primary focus:border-brand-blue focus:outline-none"
            >
              <option value="all">All Severity Grades</option>
              <option value="0">Grade 0 — No DR</option>
              <option value="1">Grade 1 — Mild DR</option>
              <option value="2">Grade 2 — Moderate DR</option>
              <option value="3">Grade 3 — Severe DR</option>
              <option value="4">Grade 4 — Proliferative DR</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <label htmlFor="history-status-filter" className="sr-only">
              Filter by processing status
            </label>
            <select
              id="history-status-filter"
              value={statusFilter}
              onChange={(e) => handleStatusChange(e.target.value)}
              className="h-10 w-full rounded-control border border-surface-border bg-white px-3 text-sm text-ink-primary focus:border-brand-blue focus:outline-none"
            >
              <option value="all">All Statuses</option>
              <option value="completed">Completed</option>
              <option value="processing">Processing</option>
              <option value="queued">Queued</option>
              <option value="failed">Failed</option>
            </select>
          </div>

          <div className="flex items-center md:col-span-1">
            <Button variant="ghost" size="sm" onClick={clearFilters} className="w-full">
              Reset
            </Button>
          </div>
        </div>
      </Card>

      {isError && (
        <AlertBanner tone="error" title="Failed to Load Screening History">
          {(error as { message?: string })?.message ?? 'Unable to query screening history.'}
        </AlertBanner>
      )}

      {isLoading ? (
        <CardSkeleton rows={5} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No Matching Screening Records"
          description="Try adjusting your search query or clearing active severity and status filters."
          action={
            <Button variant="outline" size="sm" onClick={clearFilters}>
              Clear Filters
            </Button>
          }
        />
      ) : (
        <Card interactive padding="none" className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-surface-border bg-surface-subtle text-xs font-semibold uppercase tracking-wider text-ink-muted">
                  <th className="px-3.5 py-3">Screening ID</th>
                  <th className="px-3.5 py-3">Screening Date</th>
                  <th className="px-3.5 py-3">Severity Grade</th>
                  <th className="px-3.5 py-3">Status</th>
                  <th className="px-3.5 py-3">Model Version</th>
                  <th className="px-3.5 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-surface-border">
                {data.items.map((item) => {
                  const gradeMeta =
                    item.predicted_grade !== null ? DR_GRADE_METADATA[item.predicted_grade] : null;
                  return (
                    <tr
                      key={item.screening_id}
                      className="group/row transition-colors duration-150 hover:bg-sky-50/55"
                    >
                      <td className="px-3.5 py-3.5 font-mono text-xs font-semibold text-brand-navy whitespace-nowrap">
                        {item.screening_id}
                      </td>
                      <td className="px-3.5 py-3.5 text-xs text-ink-secondary whitespace-nowrap">
                        {formatDateTime(item.created_at)}
                      </td>
                      <td className="px-3.5 py-3.5 whitespace-nowrap">
                        {gradeMeta ? (
                          <Badge tone={gradeMeta.badgeTone}>{gradeMeta.shortLabel}</Badge>
                        ) : (
                          <span className="text-xs text-ink-muted">Unavailable</span>
                        )}
                      </td>
                      <td className="px-3.5 py-3.5 whitespace-nowrap">
                        <ProcessingStatusPill status={item.status} />
                      </td>
                      <td
                        className="max-w-[175px] truncate px-3.5 py-3.5 font-mono text-xs text-ink-muted"
                        title={item.model_version ?? 'Unavailable'}
                      >
                        {item.model_version ?? 'Unavailable'}
                      </td>
                      <td className="px-3.5 py-3.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-3">
                          <Link
                            to={`/screenings/${item.screening_id}`}
                            className="inline-flex items-center gap-1 text-xs font-semibold text-brand-blue hover:text-brand-navy"
                          >
                            <span>View Results</span>
                            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                          </Link>
                          {item.status === 'completed' && (
                            <Link
                              to={`/reports/${item.screening_id}`}
                              className="inline-flex items-center gap-1 text-xs font-medium text-ink-secondary hover:text-brand-navy"
                            >
                              <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Report</span>
                            </Link>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-surface-border bg-surface-subtle px-5 py-3 text-xs text-ink-muted">
            <span className="tabular-nums">
              Showing page <strong>{data.page}</strong> of <strong>{data.total_pages}</strong> (
              {data.total} total record{data.total === 1 ? '' : 's'})
            </span>

            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                iconLeft={<ChevronLeft className="h-3.5 w-3.5" />}
              >
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => p + 1)}
                iconRight={<ChevronRight className="h-3.5 w-3.5" />}
              >
                Next
              </Button>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}
