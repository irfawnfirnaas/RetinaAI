import type { DRClassificationResult, DRGrade } from '@/types/screening';
import {
  DR_GRADE_METADATA,
  SEVERITY_CARD_CLASS,
  TOOLTIP_DEFINITIONS,
} from '@/utils/drMetadata';

const SEVERITY_GRADES: DRGrade[] = [0, 1, 2, 3, 4];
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
    <Card interactive>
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
        <div
          className={`severity-card ${SEVERITY_CARD_CLASS[grade]} severity-card-selected rounded-control border border-surface-border bg-surface-subtle p-4`}
        >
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
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-sm font-bold text-white shadow-sm"
              style={{ backgroundColor: meta.chartColor }}
            >
              {grade}
            </span>
            <span className="text-lg font-bold text-brand-navy">
              {classification.severity_label ?? meta.label}
            </span>
          </div>
        </div>

        <div className="retina-card-hover rounded-control border border-surface-border bg-surface-subtle p-4">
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

        <div className="retina-card-hover rounded-control border border-surface-border bg-surface-subtle p-4">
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

      {/* Interactive Five-Grade Reference Scale */}
      <div className="mt-5 border-t border-surface-border pt-4">
        <p className="mb-2.5 text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
          5-Stage DR Severity Reference Scale
        </p>
        <div className="grid gap-2.5 sm:grid-cols-5">
          {SEVERITY_GRADES.map((g) => {
            const gMeta = DR_GRADE_METADATA[g];
            const isSelected = g === grade;
            return (
              <div
                key={g}
                className={`severity-card ${SEVERITY_CARD_CLASS[g]} ${
                  isSelected ? 'severity-card-selected' : 'bg-surface-subtle/60'
                } rounded-control border border-surface-border p-2.5`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink-muted">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: gMeta.chartColor }}
                      aria-hidden="true"
                    />
                    G{g}
                  </span>
                  <div className="flex items-center gap-1">
                    {isSelected && (
                      <span className="rounded bg-brand-navy px-1.5 py-0.5 text-[10px] font-semibold text-white">
                        Predicted
                      </span>
                    )}
                    <Tooltip
                      label={`Explain Grade ${g}: ${gMeta.label}`}
                      content={gMeta.clinicalSummary}
                      align={g >= 3 ? 'right' : 'center'}
                    />
                  </div>
                </div>
                <p className="mt-1 text-xs font-semibold text-brand-navy">
                  Grade {g}: {gMeta.label}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </Card>
  );
}
