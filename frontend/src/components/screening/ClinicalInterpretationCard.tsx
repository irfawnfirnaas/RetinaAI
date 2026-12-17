import { Stethoscope } from 'lucide-react';
import type { DRGrade } from '@/types/screening';
import { DR_GRADE_METADATA, RESEARCH_DISCLAIMER_TEXT } from '@/utils/drMetadata';
import { Card, CardHeader } from '@/components/common/Card';

export function ClinicalInterpretationCard({ grade }: { grade: DRGrade | null | undefined }) {
  if (grade === null || grade === undefined) {
    return null;
  }

  const meta = DR_GRADE_METADATA[grade];

  return (
    <Card interactive>
      <CardHeader
        title="Screening Interpretation & Guidance"
        subtitle={`Reference interpretation for ${meta.shortLabel}`}
      />

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="rounded-control border border-surface-border bg-surface-subtle p-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-brand-navy">
            What This Grade Represents
          </p>
          <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
            {meta.interpretationText}
          </p>
        </div>

        <div className="rounded-control border border-sky-200 bg-sky-50/60 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-brand-blue">
            <Stethoscope className="h-4 w-4" aria-hidden="true" />
            <span>Professional Review Recommendation</span>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
            {meta.reviewRecommendation}
          </p>
        </div>
      </div>

      <p className="mt-4 text-xs leading-relaxed text-ink-muted">{RESEARCH_DISCLAIMER_TEXT}</p>
    </Card>
  );
}
