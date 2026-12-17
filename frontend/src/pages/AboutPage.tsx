import { Cpu, Layers, ShieldAlert, Sparkles } from 'lucide-react';
import { PageHeader } from '@/components/layout/PageHeader';
import { Card, CardHeader } from '@/components/common/Card';
import { ResearchDisclaimer } from '@/components/common/ResearchDisclaimer';
import {
  LESION_CARD_CLASS,
  LESION_CLASS_METADATA,
  LESION_CLASS_ORDER,
} from '@/utils/drMetadata';

export function AboutPage() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="About RetinaAI"
        description="An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading and Retinal Lesion Localization."
      />

      <ResearchDisclaimer />

      <div className="grid gap-6 lg:grid-cols-3">
        <Card interactive>
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-brand-navy text-white">
            <Cpu className="h-5 w-5 text-brand-teal" aria-hidden="true" />
          </div>
          <h2 className="mt-4 text-base font-semibold text-brand-navy">
            EfficientNet-B3 Classifier
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
            Performs five-stage diabetic retinopathy grading (Grade 0: No DR through Grade 4: Proliferative DR) and outputs per-grade probability distributions alongside optional confidence/uncertainty indicators.
          </p>
        </Card>

        <Card interactive>
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-brand-navy text-white">
            <Layers className="h-5 w-5 text-brand-teal" aria-hidden="true" />
          </div>
          <h2 className="mt-4 text-base font-semibold text-brand-navy">
            U-Net Lesion Segmentation
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
            Produces pixel-level spatial segmentation masks across four clinically recognized diabetic retinopathy lesion types so researchers can inspect individual pathology layers over the fundus image.
          </p>
        </Card>

        <Card interactive>
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-brand-navy text-white">
            <Sparkles className="h-5 w-5 text-brand-teal" aria-hidden="true" />
          </div>
          <h2 className="mt-4 text-base font-semibold text-brand-navy">
            Grad-CAM Explainability
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
            Highlights salient regions influencing EfficientNet-B3 classification decisions. Grad-CAM explains model attention and is strictly distinct from pixel-level lesion segmentation.
          </p>
        </Card>
      </div>

      <Card interactive>
        <CardHeader
          title="Standardized Lesion Color Legend"
          subtitle="Consistent color encoding across RetinaAI overlays and reports"
        />
        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {LESION_CLASS_ORDER.map((key) => {
            const lesion = LESION_CLASS_METADATA[key];
            return (
              <div
                key={key}
                className={`lesion-card ${LESION_CARD_CLASS[key]} rounded-control border border-surface-border bg-surface-subtle p-4`}
              >
                <div className="flex items-center gap-2">
                  <span
                    className="lesion-indicator h-3.5 w-3.5 rounded-sm border border-black/15"
                    style={{ backgroundColor: lesion.colorHex }}
                    aria-hidden="true"
                  />
                  <span className="lesion-title text-sm font-semibold text-brand-navy">
                    {lesion.label}
                  </span>
                </div>
                <p className="mt-2 text-xs leading-relaxed text-ink-secondary">
                  {lesion.description}
                </p>
              </div>
            );
          })}
        </div>
      </Card>

      <Card interactive>
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
          <div className="text-sm leading-relaxed text-ink-secondary">
            <p className="font-semibold text-brand-navy">Scope &amp; Intended Use</p>
            <p className="mt-1">
              RetinaAI is designed for academic evaluation, model interpretability inspection, and research prototyping. It is not cleared or certified as a medical device and must not be used for clinical diagnosis, patient triage, or treatment planning.
            </p>
          </div>
        </div>
      </Card>
    </div>
  );
}
