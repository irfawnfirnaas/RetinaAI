import type { DRClassificationResult } from '@/types/screening';
import { DR_GRADE_METADATA, TOOLTIP_DEFINITIONS } from '@/utils/drMetadata';
import { formatProbabilityPercent } from '@/utils/formatters';
import { Badge } from '@/components/common/Badge';
import { Card, CardHeader } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';
import { Tooltip } from '@/components/common/Tooltip';

export function DRClassificationCard({
  classification,
}: {
  classification: DRClassificationResult | null;
}) {
  if (!classification || classification.predicted_grade === null) {
    return (
      <Card>
        <CardHeader
          title="DR Severity Classification"
          titleSuffix={
            <Tooltip
              label="Explain DR severity classification"
              content={TOOLTIP_DEFINITIONS.drSeverity}
            />
          }
        />
        <EmptyState
          title="Classification Output Unavailable"
          description="Severity grade and confidence metrics were not supplied for this screening record."
          className="mt-4 py-8"
        />
      </Card>
    );
  }

  const grade = classification.predicted_grade;
  const meta = DR_GRADE_METADATA[grade];
  const drPresent =
    classification.dr_present !== null ? classification.dr_present : grade > 0;

  return (
    <Card>
      <CardHeader
        title="DR Severity Classification"
        titleSuffix={
          <Tooltip
            label="Explain DR severity classification"
            content={TOOLTIP_DEFINITIONS.drSeverity}
          />
        }
        subtitle={
          classification.model_version
            ? `Model: ${classification.model_version}`
            : 'EfficientNet-B3 Five-Stage Output'
        }
        action={
          <Badge tone={drPresent ? 'warning' : 'success'}>
            {drPresent ? 'DR Detected (Positive)' : 'No DR Detected (Negative)'}
          </Badge>
        }
      />

      <div className="mt-5 grid gap-4 sm:grid-cols-3">
        <div className="rounded-control border border-surface-border bg-surface-subtle p-4 transition-[border-color,box-shadow] duration-[180ms] hover:border-brand-blue/30 hover:shadow-sm">
          <div className="flex items-center gap-1.5">
            <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
              Predicted Grade
            </p>
            <Tooltip
              label="Explain DR severity grades"
              content={meta.clinicalSummary}
            />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-sm font-bold text-white"
              style={{ backgroundColor: meta.chartColor }}
            >
              {grade}
            </span>
            <span className="text-lg font-bold text-brand-navy">
              {classification.severity_label ?? meta.label}
            </span>
          </div>
        </div>

        <div className="rounded-control border border-surface-border bg-surface-subtle p-4 transition-[border-color,box-shadow] duration-[180ms] hover:border-brand-blue/30 hover:shadow-sm">
          <div className="flex items-center gap-1.5">
            <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
              Model Confidence
            </p>
            <Tooltip
              label="Explain prediction confidence"
              content={TOOLTIP_DEFINITIONS.predictionConfidence}
            />
          </div>
          <div className="mt-2 flex items-center gap-1.5">
            <p className="text-2xl font-bold text-ink-primary tabular-nums">
              {classification.confidence !== null
                ? formatProbabilityPercent(classification.confidence)
                : 'Unavailable'}
            </p>
            {classification.confidence === null && (
              <Tooltip
                label="Why confidence is unavailable"
                content={TOOLTIP_DEFINITIONS.unavailableOutput}
              />
            )}
          </div>
          <p className="mt-0.5 text-xs text-ink-muted">Top-class softmax score</p>
        </div>

        <div className="rounded-control border border-surface-border bg-surface-subtle p-4 transition-[border-color,box-shadow] duration-[180ms] hover:border-brand-blue/30 hover:shadow-sm">
          <div className="flex items-center gap-1.5">
            <p className="text-xs font-medium uppercase tracking-wider text-ink-muted">
              Uncertainty
            </p>
            <Tooltip
              label="Explain predictive uncertainty"
              content={TOOLTIP_DEFINITIONS.uncertainty}
            />
          </div>
          <div className="mt-2 flex items-center gap-1.5">
            <p className="text-2xl font-bold text-ink-primary tabular-nums">
              {classification.uncertainty !== null
                ? formatProbabilityPercent(classification.uncertainty)
                : 'Unavailable'}
            </p>
            {classification.uncertainty === null && (
              <Tooltip
                label="Why uncertainty is unavailable"
                content={TOOLTIP_DEFINITIONS.unavailableOutput}
                align="right"
              />
            )}
          </div>
          <p className="mt-0.5 text-xs text-ink-muted">Supplied when estimated by backend</p>
        </div>
      </div>
    </Card>
  );
}
