import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Cpu,
  Eye,
  FileText,
  Layers,
  Microscope,
  ShieldAlert,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  DR_GRADE_METADATA,
  LESION_CARD_CLASS,
  LESION_CLASS_METADATA,
  LESION_CLASS_ORDER,
  RESEARCH_DISCLAIMER_TEXT,
  SEVERITY_CARD_CLASS,
} from '@/utils/drMetadata';
import type { DRGrade } from '@/types/screening';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { Tooltip } from '@/components/common/Tooltip';

const GRADES: DRGrade[] = [0, 1, 2, 3, 4];

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Fundus Image Submission',
    description:
      'Upload a standard JPG or PNG retinal fundus image with client-side format, integrity, and size checks.',
    icon: Upload,
  },
  {
    step: '02',
    title: 'DR Severity Grading',
    description:
      'EfficientNet-B3 evaluates global retinal features to produce a 5-stage DR classification and class probabilities.',
    icon: Activity,
  },
  {
    step: '03',
    title: 'Lesion Segmentation',
    description:
      'U-Net segments four clinically relevant retinal lesion classes for interactive layer-by-layer inspection.',
    icon: Layers,
  },
  {
    step: '04',
    title: 'Grad-CAM & Reporting',
    description:
      'Grad-CAM highlights classification attention regions and compiles a structured, exportable research report.',
    icon: FileText,
  },
];

const ARCHITECTURE_MODULES = [
  {
    name: 'EfficientNet-B3',
    role: 'Five-Stage DR Classification',
    icon: Cpu,
    details:
      'Compound-scaled convolutional backbone designed for multi-class diabetic retinopathy grading across Grades 0 through 4 with per-grade probability outputs.',
  },
  {
    name: 'U-Net Segmentation',
    role: 'Pixel-Level Lesion Localization',
    icon: Microscope,
    details:
      'Encoder-decoder segmentation architecture with skip connections producing spatial masks for microaneurysms, hemorrhages, hard exudates, and soft exudates.',
  },
  {
    name: 'Grad-CAM',
    role: 'Classification Explainability',
    icon: Sparkles,
    details:
      'Gradient-weighted Class Activation Mapping visualizes regions influencing EfficientNet-B3 predictions, clearly distinguished from pixel-level lesion segmentation.',
  },
];

export function LandingPage() {
  return (
    <div>
      {/* Hero Section */}
      <section className="border-b border-surface-border bg-white">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-20 lg:px-8">
          <div className="grid items-center gap-12 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <Badge tone="teal" className="mb-4">
                Explainable Ophthalmic Research Prototype
              </Badge>
              <h1 className="text-3xl font-bold tracking-tight text-brand-navy sm:text-4xl lg:text-[2.65rem] lg:leading-[1.15]">
                An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading and Retinal Lesion Localization.
              </h1>
              <p className="mt-5 max-w-2xl text-base leading-relaxed text-ink-secondary sm:text-lg">
                RetinaAI combines multi-stage severity classification, four-class retinal lesion segmentation, and Grad-CAM visual explainability in a transparent research screening interface.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-3.5">
                <Link to="/screenings/new">
                  <Button size="lg" iconRight={<ArrowRight className="h-4 w-4" />}>
                    Start Screening
                  </Button>
                </Link>
                <a href="#overview">
                  <Button variant="outline" size="lg">
                    Explore the System
                  </Button>
                </a>
              </div>

              <div className="mt-8 flex items-start gap-2.5 rounded-card border border-amber-200 bg-amber-50/70 p-3.5 text-xs leading-relaxed text-amber-950">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
                <span>{RESEARCH_DISCLAIMER_TEXT}</span>
              </div>
            </div>

            <div className="lg:col-span-5">
              <div className="retina-card retina-card-hover bg-surface-subtle p-6 shadow-elevated">
                <div className="flex items-center justify-between border-b border-surface-border pb-4">
                  <div className="flex items-center gap-2.5">
                    <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-navy text-white">
                      <Eye className="h-4 w-4 text-brand-teal" aria-hidden="true" />
                    </span>
                    <div>
                      <p className="text-sm font-semibold text-brand-navy">System Capabilities</p>
                      <p className="text-xs text-ink-muted">Research Pipeline Summary</p>
                    </div>
                  </div>
                  <Badge tone="info">5 Grades · 4 Lesions</Badge>
                </div>

                <dl className="mt-5 space-y-4 text-sm">
                  <div className="flex items-start justify-between gap-4 border-b border-surface-border pb-3">
                    <dt className="font-medium text-ink-secondary">DR Screening &amp; Grading</dt>
                    <dd className="text-right font-semibold text-brand-navy">Grades 0 – 4</dd>
                  </div>
                  <div className="flex items-start justify-between gap-4 border-b border-surface-border pb-3">
                    <dt className="font-medium text-ink-secondary">Classification Backbone</dt>
                    <dd className="text-right font-mono text-xs font-semibold text-brand-blue">
                      EfficientNet-B3
                    </dd>
                  </div>
                  <div className="flex items-start justify-between gap-4 border-b border-surface-border pb-3">
                    <dt className="font-medium text-ink-secondary">Lesion Segmentation</dt>
                    <dd className="text-right font-mono text-xs font-semibold text-brand-blue">
                      U-Net (4 Classes)
                    </dd>
                  </div>
                  <div className="flex items-start justify-between gap-4">
                    <dt className="font-medium text-ink-secondary">Explainability &amp; Output</dt>
                    <dd className="text-right font-mono text-xs font-semibold text-brand-teal">
                      Grad-CAM + PDF Report
                    </dd>
                  </div>
                </dl>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Diabetic Retinopathy Overview */}
      <section id="overview" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <p className="text-xs font-semibold uppercase tracking-wider text-brand-teal">
            Clinical Research Context
          </p>
          <h2 className="mt-2 text-2xl font-bold tracking-tight text-brand-navy sm:text-3xl">
            Understanding Diabetic Retinopathy
          </h2>
          <p className="mt-4 text-sm leading-relaxed text-ink-secondary sm:text-base">
            Diabetic retinopathy (DR) is a microvascular complication of diabetes mellitus affecting the retina. Progressive damage to retinal capillaries can lead to fluid leakage, focal ischemia, and abnormal neovascularization. Automated deep-learning research pipelines aim to assist preliminary image triage by pairing whole-image severity grading with localized lesion segmentation and interpretable attention maps.
          </p>
        </div>
      </section>

      {/* 5-Stage Severity Classification */}
      <section id="severity-scale" className="border-y border-surface-border bg-white py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl">
            <p className="text-xs font-semibold uppercase tracking-wider text-brand-teal">
              Five-Stage Classification
            </p>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-brand-navy sm:text-3xl">
              Diabetic Retinopathy Severity Grades
            </h2>
            <p className="mt-2 text-sm text-ink-muted">
              RetinaAI structures classification outputs along the standard five-level diabetic retinopathy severity scale.
            </p>
          </div>

          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            {GRADES.map((grade) => {
              const meta = DR_GRADE_METADATA[grade];
              return (
                <div
                  key={grade}
                  className={`severity-card ${SEVERITY_CARD_CLASS[grade]} group flex flex-col rounded-card border border-surface-border bg-surface-subtle p-5 shadow-card`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-bold text-ink-muted transition-colors duration-150 group-hover:text-brand-navy">
                      GRADE {grade}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <Tooltip
                        label={`Explain Grade ${grade}: ${meta.label}`}
                        content={meta.clinicalSummary}
                        align="right"
                      />
                      <span
                        className="h-3 w-3 rounded-full ring-2 ring-black/5 transition-transform duration-150 group-hover:scale-110"
                        style={{ backgroundColor: meta.chartColor }}
                        aria-hidden="true"
                      />
                    </div>
                  </div>
                  <h3 className="mt-2 text-base font-semibold text-brand-navy transition-colors duration-150">
                    {meta.label}
                  </h3>
                  <p className="mt-2 text-xs leading-relaxed text-ink-secondary">
                    {meta.clinicalSummary}
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* 4 Lesion Classes */}
      <section id="lesion-classes" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <p className="text-xs font-semibold uppercase tracking-wider text-brand-teal">
            U-Net Localization Targets
          </p>
          <h2 className="mt-2 text-2xl font-bold tracking-tight text-brand-navy sm:text-3xl">
            Four Retinal Lesion Classes
          </h2>
          <p className="mt-2 text-sm text-ink-muted">
            Each segmented lesion class uses a consistent color-coding convention across all interactive overlays and legends.
          </p>
        </div>

        <div className="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {LESION_CLASS_ORDER.map((key) => {
            const lesion = LESION_CLASS_METADATA[key];
            return (
              <div
                key={key}
                className={`lesion-card ${LESION_CARD_CLASS[key]} rounded-card border border-surface-border bg-white p-5 shadow-card`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span
                      className="lesion-indicator h-3.5 w-3.5 rounded-sm border border-black/15"
                      style={{ backgroundColor: lesion.colorHex }}
                      aria-hidden="true"
                    />
                    <h3 className="lesion-title text-base font-semibold text-brand-navy">
                      {lesion.label}
                    </h3>
                  </div>
                  <Tooltip
                    label={`About ${lesion.label}`}
                    content={lesion.description}
                    align="right"
                  />
                </div>
                <p className="mt-3 text-xs leading-relaxed text-ink-secondary">
                  {lesion.description}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Screening Workflow */}
      <section className="border-y border-surface-border bg-white py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl">
            <p className="text-xs font-semibold uppercase tracking-wider text-brand-teal">
              End-to-End Pipeline
            </p>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-brand-navy sm:text-3xl">
              How the AI Screening Workflow Operates
            </h2>
          </div>

          <div className="mt-8 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
            {WORKFLOW_STEPS.map((item) => {
              const Icon = item.icon;
              return (
                <div
                  key={item.step}
                  className="retina-card retina-card-hover bg-surface-subtle p-5"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-bold text-brand-blue">
                      STEP {item.step}
                    </span>
                    <Icon className="h-5 w-5 text-brand-navy" aria-hidden="true" />
                  </div>
                  <h3 className="mt-3 text-base font-semibold text-brand-navy">{item.title}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-ink-secondary">
                    {item.description}
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Architecture Overview */}
      <section id="architecture" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <p className="text-xs font-semibold uppercase tracking-wider text-brand-teal">
            System Architecture
          </p>
          <h2 className="mt-2 text-2xl font-bold tracking-tight text-brand-navy sm:text-3xl">
            Deep Learning &amp; Explainability Stack
          </h2>
          <p className="mt-2 text-sm text-ink-muted">
            Classification, spatial segmentation, and gradient-based explainability operate as complementary stages.
          </p>
        </div>

        <div className="mt-8 grid gap-6 lg:grid-cols-3">
          {ARCHITECTURE_MODULES.map((mod) => {
            const Icon = mod.icon;
            return (
              <div
                key={mod.name}
                className="retina-card retina-card-hover p-6"
              >
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-brand-navy text-white">
                  <Icon className="h-5 w-5 text-brand-teal" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-lg font-semibold text-brand-navy">{mod.name}</h3>
                <p className="text-xs font-medium text-brand-blue">{mod.role}</p>
                <p className="mt-3 text-sm leading-relaxed text-ink-secondary">{mod.details}</p>
              </div>
            );
          })}
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-4 rounded-card border border-surface-border bg-brand-navy p-6 text-white sm:flex-row sm:items-center sm:p-8">
          <div>
            <h3 className="text-lg font-semibold">Ready to evaluate the screening workspace?</h3>
            <p className="mt-1 text-sm text-slate-300">
              Submit a retinal fundus photograph or inspect sample screenings in the dashboard.
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <Link to="/dashboard">
              <Button variant="outline" className="border-white/25 bg-white/10 text-white hover:bg-white/20">
                Open Dashboard
              </Button>
            </Link>
            <Link to="/screenings/new">
              <Button className="bg-brand-teal text-white hover:bg-teal-700">
                Start Screening
              </Button>
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
