import type { ScreeningRecord } from '@/types/screening';
import { TOOLTIP_DEFINITIONS } from '@/utils/drMetadata';
import { formatDateTime } from '@/utils/formatters';
import { Card } from '@/components/common/Card';
import { ImageQualityPill, ProcessingStatusPill } from '@/components/common/StatusPill';
import { Tooltip } from '@/components/common/Tooltip';

export function ScreeningSummaryCard({ screening }: { screening: ScreeningRecord }) {
  return (
    <Card interactive>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
            Screening ID
          </p>
          <p className="mt-1 font-mono text-sm font-semibold text-brand-navy">
            {screening.screening_id}
          </p>
          <p className="mt-0.5 text-xs text-ink-muted">
            Submitted {formatDateTime(screening.created_at)}
          </p>
        </div>

        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
            Processing Status
          </p>
          <div className="mt-1.5">
            <ProcessingStatusPill status={screening.status} />
          </div>
          {screening.status_message && (
            <p className="mt-1 text-xs text-ink-muted">{screening.status_message}</p>
          )}
          {screening.processing_duration_seconds !== null &&
            screening.processing_duration_seconds !== undefined && (
              <p className="mt-0.5 text-xs text-ink-muted tabular-nums">
                Inference time: {screening.processing_duration_seconds.toFixed(2)}s
              </p>
            )}
        </div>

        <div>
          <div className="flex items-center gap-1.5">
            <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
              Image Quality
            </p>
            <Tooltip
              label="Explain image quality assessment"
              content={TOOLTIP_DEFINITIONS.imageQuality}
            />
          </div>
          <div className="mt-1.5 flex items-center gap-1.5">
            <ImageQualityPill quality={screening.image_quality} />
            {screening.image_quality === 'unavailable' && (
              <Tooltip
                label="Why image quality is unavailable"
                content={TOOLTIP_DEFINITIONS.unavailableOutput}
              />
            )}
          </div>
          {screening.image_quality_notes && (
            <p className="mt-1 text-xs text-ink-muted">{screening.image_quality_notes}</p>
          )}
        </div>

        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
            Model Version
          </p>
          <div className="mt-1 flex items-center gap-1.5">
            <p className="font-mono text-xs font-medium text-ink-primary break-all">
              {screening.model_version ?? 'Unavailable'}
            </p>
            {!screening.model_version && (
              <Tooltip
                label="Why model version is unavailable"
                content={TOOLTIP_DEFINITIONS.unavailableOutput}
                align="right"
              />
            )}
          </div>
          {screening.image_filename && (
            <p className="mt-0.5 truncate text-xs text-ink-muted">
              File: {screening.image_filename}
            </p>
          )}
        </div>
      </div>
    </Card>
  );
}
