import type { DRGrade, ScreeningReport } from '@/types/screening';
import {
  DR_GRADE_METADATA,
  IMAGE_QUALITY_LABELS,
  LESION_CLASS_METADATA,
  LESION_CLASS_ORDER,
} from '@/utils/drMetadata';
import { formatDateTime, formatProbabilityPercent } from '@/utils/formatters';
import { BrandLogo } from '@/components/layout/BrandLogo';
import { Badge } from '@/components/common/Badge';

const GRADES: DRGrade[] = [0, 1, 2, 3, 4];

export function PrintableReportView({ report }: { report: ScreeningReport }) {
  const grade = report.classification?.predicted_grade;
  const gradeMeta = grade !== null && grade !== undefined ? DR_GRADE_METADATA[grade] : null;
  const probabilities = report.classification?.grade_probabilities;
  const gradCamSrc = report.grad_cam?.overlay_url ?? report.grad_cam?.heatmap_url ?? null;

  return (
    <article className="print-container mx-auto max-w-4xl rounded-card border border-surface-border bg-white p-6 shadow-card sm:p-10">
      {/* Report Header */}
      <header className="flex flex-wrap items-start justify-between gap-4 border-b border-surface-border pb-6">
        <div>
          <BrandLogo to="/dashboard" showSubtitle />
          <p className="mt-3 text-xs font-semibold uppercase tracking-wider text-ink-muted">
            Diabetic Retinopathy Research Screening Report
          </p>
        </div>
        <div className="text-left sm:text-right text-xs text-ink-secondary space-y-1">
          <p>
            <span className="text-ink-muted">Report ID:</span>{' '}
            <span className="font-mono font-semibold text-brand-navy">{report.report_id}</span>
          </p>
          <p>
            <span className="text-ink-muted">Screening Reference:</span>{' '}
            <span className="font-mono font-semibold text-brand-navy">{report.screening_id}</span>
          </p>
          <p>
            <span className="text-ink-muted">Screening Date:</span>{' '}
            <span>{formatDateTime(report.screening_date)}</span>
          </p>
          <p>
            <span className="text-ink-muted">Generated:</span>{' '}
            <span>{formatDateTime(report.generated_at)}</span>
          </p>
        </div>
      </header>

      {/* Metadata Summary */}
      <section className="print-break-inside-avoid mt-6 grid gap-4 rounded-control border border-surface-border bg-surface-subtle p-4 sm:grid-cols-3 text-xs">
        <div>
          <p className="font-semibold uppercase tracking-wider text-ink-muted">Image Quality</p>
          <p className="mt-1 text-sm font-semibold text-ink-primary">
            {IMAGE_QUALITY_LABELS[report.image_quality]}
          </p>
          {report.image_quality_notes && (
            <p className="mt-0.5 text-ink-muted">{report.image_quality_notes}</p>
          )}
        </div>
        <div>
          <p className="font-semibold uppercase tracking-wider text-ink-muted">DR Severity Result</p>
          <p className="mt-1 text-sm font-bold text-brand-navy">
            {gradeMeta ? gradeMeta.shortLabel : 'Unavailable'}
          </p>
          <p className="mt-0.5 text-ink-muted">
            {report.classification?.dr_present === true
              ? 'DR Detected (Positive)'
              : report.classification?.dr_present === false
                ? 'No DR Detected (Negative)'
                : 'Presence status unavailable'}
          </p>
        </div>
        <div>
          <p className="font-semibold uppercase tracking-wider text-ink-muted">Model Version</p>
          <p className="mt-1 font-mono text-xs font-medium text-ink-primary break-all">
            {report.model_version ?? 'Unavailable'}
          </p>
        </div>
      </section>

      {/* Severity Probabilities */}
      <section className="print-break-inside-avoid mt-7">
        <h2 className="text-sm font-bold uppercase tracking-wider text-brand-navy">
          1. Five-Stage Severity Probabilities
        </h2>
        {probabilities ? (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-y border-surface-border bg-surface-subtle text-ink-muted">
                  <th className="px-3 py-2">Grade</th>
                  <th className="px-3 py-2">Category</th>
                  <th className="px-3 py-2 text-right">Predicted Probability</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-surface-border">
                {GRADES.map((g) => {
                  const isPredicted = g === grade;
                  return (
                    <tr key={g} className={isPredicted ? 'bg-sky-50/60 font-semibold' : ''}>
                      <td className="px-3 py-2 font-mono">Grade {g}</td>
                      <td className="px-3 py-2">
                        {DR_GRADE_METADATA[g].label}
                        {isPredicted && (
                          <Badge tone="info" className="ml-2">
                            Predicted
                          </Badge>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums">
                        {formatProbabilityPercent(probabilities[g])}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="mt-2 text-xs text-ink-muted">
            Per-grade probability distribution is unavailable for this record.
          </p>
        )}

        {gradeMeta && (
          <div className="mt-4 rounded-control border border-surface-border p-3.5 text-xs leading-relaxed text-ink-secondary">
            <p className="font-semibold text-ink-primary">Interpretation &amp; Review Guidance</p>
            <p className="mt-1">{gradeMeta.interpretationText}</p>
            <p className="mt-1.5 font-medium text-brand-navy">{gradeMeta.reviewRecommendation}</p>
          </div>
        )}
      </section>

      {/* Lesion Localization Summary */}
      <section className="print-break-inside-avoid mt-7">
        <h2 className="text-sm font-bold uppercase tracking-wider text-brand-navy">
          2. Retinal Lesion Localization Summary (U-Net)
        </h2>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          {LESION_CLASS_ORDER.map((key) => {
            const meta = LESION_CLASS_METADATA[key];
            const cls = report.lesion_segmentation?.classes?.[key];
            return (
              <div
                key={key}
                className="flex items-center justify-between rounded-control border border-surface-border p-3 text-xs"
              >
                <div className="flex items-center gap-2">
                  <span
                    className="h-3 w-3 rounded-sm border border-black/10"
                    style={{ backgroundColor: meta.colorHex }}
                    aria-hidden="true"
                  />
                  <span className="font-semibold text-ink-primary">{meta.label}</span>
                </div>
                <span className="text-ink-muted">
                  {cls?.available
                    ? cls.detected === true
                      ? `Detected${
                          cls.coverage_percent !== null && cls.coverage_percent !== undefined
                            ? ` (${cls.coverage_percent.toFixed(2)}%)`
                            : ''
                        }`
                      : cls.detected === false
                        ? 'Not detected'
                        : 'Mask available'
                    : 'Unavailable'}
                </span>
              </div>
            );
          })}
        </div>
      </section>

      {/* Fundus & Grad-CAM Visualization */}
      <section className="print-break-inside-avoid mt-7">
        <h2 className="text-sm font-bold uppercase tracking-wider text-brand-navy">
          3. Visual Reference &amp; Grad-CAM Explainability
        </h2>
        <div className="mt-3 grid gap-4 sm:grid-cols-2">
          <div className="rounded-control border border-surface-border p-3">
            <p className="mb-2 text-xs font-semibold text-ink-secondary">Submitted Fundus Image</p>
            {report.original_image_url ? (
              <img
                src={report.original_image_url}
                alt={`Fundus image for ${report.screening_id}`}
                className="h-52 w-full rounded bg-slate-950 object-contain"
              />
            ) : (
              <div className="flex h-52 items-center justify-center rounded bg-slate-100 text-xs text-ink-muted">
                Original image unavailable
              </div>
            )}
          </div>

          <div className="rounded-control border border-surface-border p-3">
            <p className="mb-2 text-xs font-semibold text-ink-secondary">
              Grad-CAM Attention Map (Non-Diagnostic)
            </p>
            {report.grad_cam?.available && gradCamSrc ? (
              <img
                src={gradCamSrc}
                alt={`Grad-CAM visualization for ${report.screening_id}`}
                className="h-52 w-full rounded bg-slate-950 object-contain"
              />
            ) : (
              <div className="flex h-52 items-center justify-center rounded bg-slate-100 px-4 text-center text-xs text-ink-muted">
                {report.grad_cam?.unavailable_reason ?? 'Grad-CAM visualization unavailable.'}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Research Disclaimer */}
      <footer className="print-break-inside-avoid mt-8 rounded-control border border-amber-200 bg-amber-50/75 p-4 text-xs leading-relaxed text-amber-950">
        <p className="font-semibold">Research-Use Disclaimer</p>
        <p className="mt-1">{report.disclaimer}</p>
      </footer>
    </article>
  );
}
