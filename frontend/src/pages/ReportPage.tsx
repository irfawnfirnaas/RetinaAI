import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Download, FileText, Printer } from 'lucide-react';
import { useScreeningReport } from '@/hooks/useScreeningReport';
import { useScreeningsList } from '@/hooks/useScreeningsList';
import { formatDateTime } from '@/utils/formatters';
import { DR_GRADE_METADATA } from '@/utils/drMetadata';
import { PageHeader } from '@/components/layout/PageHeader';
import { AlertBanner } from '@/components/common/AlertBanner';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { Card } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';
import { CardSkeleton } from '@/components/common/LoadingSkeleton';
import { PrintableReportView } from '@/components/reports/PrintableReportView';

function ReportSelectorList() {
  const { data, isLoading, isError, error } = useScreeningsList({
    page: 1,
    page_size: 20,
    status: 'completed',
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="Screening Reports"
        description="Select a completed screening record to view and export its structured PDF research report."
      />

      {isError && (
        <AlertBanner tone="error" title="Unable to Load Completed Screenings">
          {(error as { message?: string })?.message ?? 'Failed to retrieve screening list.'}
        </AlertBanner>
      )}

      {isLoading ? (
        <CardSkeleton rows={4} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No Completed Screenings Available"
          description="Reports are generated once a retinal screening finishes AI processing."
          action={
            <Link to="/screenings/new">
              <Button size="sm">Start New Screening</Button>
            </Link>
          }
        />
      ) : (
        <Card interactive padding="none" className="overflow-hidden">
          <div className="divide-y divide-surface-border">
            {data.items.map((item) => {
              const gradeMeta =
                item.predicted_grade !== null ? DR_GRADE_METADATA[item.predicted_grade] : null;
              return (
                <div
                  key={item.screening_id}
                  className="flex flex-wrap items-center justify-between gap-4 px-5 py-4 transition-colors duration-150 hover:bg-sky-50/50"
                >
                  <div>
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono text-sm font-semibold text-brand-navy">
                        {item.screening_id}
                      </span>
                      {gradeMeta && <Badge tone={gradeMeta.badgeTone}>{gradeMeta.shortLabel}</Badge>}
                    </div>
                    <p className="mt-1 text-xs text-ink-muted">
                      Screened {formatDateTime(item.created_at)} · Model:{' '}
                      {item.model_version ?? 'Unavailable'}
                    </p>
                  </div>

                  <Link to={`/reports/${item.screening_id}`}>
                    <Button variant="outline" size="sm" iconLeft={<FileText className="h-4 w-4" />}>
                      Open Report
                    </Button>
                  </Link>
                </div>
              );
            })}
          </div>
        </Card>
      )}
    </div>
  );
}

export function ReportPage() {
  const { screeningId } = useParams<{ screeningId: string }>();
  const { data: report, isLoading, isError, error } = useScreeningReport(screeningId);

  if (!screeningId) {
    return <ReportSelectorList />;
  }

  const handlePrintPdf = () => {
    window.print();
  };

  return (
    <div className="space-y-6">
      <div className="no-print">
        <PageHeader
          title={`Report · ${screeningId}`}
          description="Structured research screening report formatted for review and PDF export."
          actions={
            <div className="flex flex-wrap gap-2">
              <Link to={`/screenings/${screeningId}`}>
                <Button variant="outline" size="sm" iconLeft={<ArrowLeft className="h-4 w-4" />}>
                  Back to Results
                </Button>
              </Link>
              {report?.download_pdf_url && (
                <a href={report.download_pdf_url} target="_blank" rel="noopener noreferrer">
                  <Button variant="secondary" size="sm" iconLeft={<Download className="h-4 w-4" />}>
                    Download Backend PDF
                  </Button>
                </a>
              )}
              <Button
                size="sm"
                disabled={!report}
                onClick={handlePrintPdf}
                iconLeft={<Printer className="h-4 w-4" />}
              >
                Download / Print PDF
              </Button>
            </div>
          }
        />
      </div>

      {isLoading && <CardSkeleton rows={8} />}

      {isError && (
        <AlertBanner tone="error" title="Unable to Load Screening Report">
          {(error as { message?: string })?.message ??
            'The screening report could not be retrieved from the backend.'}
        </AlertBanner>
      )}

      {report && <PrintableReportView report={report} />}
    </div>
  );
}
