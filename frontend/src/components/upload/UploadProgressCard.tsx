import { Link } from 'react-router-dom';
import { ArrowRight, CheckCircle2, Loader2 } from 'lucide-react';
import type { ProcessingStatus } from '@/types/screening';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { ProcessingStatusPill } from '@/components/common/StatusPill';

interface UploadProgressCardProps {
  uploadProgress: number;
  isUploading: boolean;
  screeningId?: string | null;
  screeningStatus?: ProcessingStatus | null;
  statusMessage?: string | null;
}

export function UploadProgressCard({
  uploadProgress,
  isUploading,
  screeningId,
  screeningStatus,
  statusMessage,
}: UploadProgressCardProps) {
  return (
    <Card
      interactive
      className={screeningStatus === 'completed' ? 'border-emerald-300/80' : undefined}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          {screeningStatus === 'completed' ? (
            <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden="true" />
          ) : (
            <Loader2 className="h-5 w-5 animate-spin text-brand-blue" aria-hidden="true" />
          )}
          <h3 className="text-sm font-semibold text-ink-primary">
            {isUploading
              ? 'Uploading Retinal Image…'
              : screeningStatus === 'completed'
                ? 'Screening Complete'
                : 'AI Screening Pipeline Active'}
          </h3>
        </div>
        {screeningStatus && <ProcessingStatusPill status={screeningStatus} />}
      </div>

      <div className="mt-4">
        <div className="flex justify-between text-xs text-ink-muted tabular-nums">
          <span>{isUploading ? 'Transferring image to FastAPI backend' : 'Transfer complete'}</span>
          <span>{uploadProgress}%</span>
        </div>
        <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-slate-100">
          <div
            className="h-full rounded-full bg-brand-teal transition-all duration-300"
            style={{ width: `${Math.min(100, Math.max(0, uploadProgress))}%` }}
          />
        </div>
      </div>

      {screeningId && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-control border border-surface-border bg-surface-subtle p-3">
          <div>
            <p className="text-xs text-ink-muted">Assigned Screening ID</p>
            <p className="font-mono text-sm font-semibold text-brand-navy">{screeningId}</p>
            {statusMessage && <p className="mt-0.5 text-xs text-ink-secondary">{statusMessage}</p>}
          </div>
          <Link to={`/screenings/${screeningId}`}>
            <Button size="sm" iconRight={<ArrowRight className="h-4 w-4" />}>
              View Screening Results
            </Button>
          </Link>
        </div>
      )}
    </Card>
  );
}
