import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Activity, ArrowLeft, FileText, Layers, Sparkles } from 'lucide-react';
import { useScreeningPolling } from '@/hooks/useScreeningPolling';
import { PageHeader } from '@/components/layout/PageHeader';
import { AlertBanner } from '@/components/common/AlertBanner';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { CardSkeleton } from '@/components/common/LoadingSkeleton';
import { ScreeningSummaryCard } from '@/components/screening/ScreeningSummaryCard';
import { DRClassificationCard } from '@/components/screening/DRClassificationCard';
import { GradeProbabilitiesChart } from '@/components/screening/GradeProbabilitiesChart';
import { ClinicalInterpretationCard } from '@/components/screening/ClinicalInterpretationCard';
import { LesionOverlayViewer } from '@/components/visualization/LesionOverlayViewer';
import { GradCamViewer } from '@/components/visualization/GradCamViewer';

type DetailTab = 'classification' | 'lesions' | 'gradcam';

export function ScreeningDetailPage() {
  const { screeningId } = useParams<{ screeningId: string }>();
  const [activeTab, setActiveTab] = useState<DetailTab>('classification');

  const { data: screening, isLoading, isError, error } = useScreeningPolling(screeningId);

  if (isLoading) {
    return (
      <div className="space-y-6">
        <CardSkeleton rows={3} />
        <CardSkeleton rows={5} />
      </div>
    );
  }

  if (isError || !screening) {
    return (
      <div className="space-y-4">
        <Link to="/history">
          <Button variant="outline" size="sm" iconLeft={<ArrowLeft className="h-4 w-4" />}>
            Back to Screening History
          </Button>
        </Link>
        <AlertBanner tone="error" title="Unable to Retrieve Screening">
          {(error as { message?: string })?.message ??
            'The requested screening record could not be loaded.'}
        </AlertBanner>
      </div>
    );
  }

  const isPending = screening.status === 'queued' || screening.status === 'processing';
  const isFailed = screening.status === 'failed';

  return (
    <div className="space-y-6">
      <PageHeader
        title={`Screening ${screening.screening_id}`}
        description="Diabetic retinopathy severity grading, lesion segmentation overlays, and Grad-CAM explainability."
        badge={screening.is_sample_data ? <Badge tone="warning">Sample Record</Badge> : undefined}
        actions={
          <div className="flex flex-wrap gap-2">
            <Link to="/history">
              <Button variant="outline" size="sm" iconLeft={<ArrowLeft className="h-4 w-4" />}>
                History
              </Button>
            </Link>
            <Link to={`/reports/${screening.screening_id}`}>
              <Button
                size="sm"
                disabled={isPending || isFailed}
                iconLeft={<FileText className="h-4 w-4" />}
              >
                Screening Report
              </Button>
            </Link>
          </div>
        }
      />

      <ScreeningSummaryCard screening={screening} />

      {isPending && (
        <AlertBanner tone="info" title="AI Screening In Progress">
          This screening is currently <strong>{screening.status}</strong>. The page polls the backend automatically and will render results as soon as inference completes.
        </AlertBanner>
      )}

      {isFailed && (
        <AlertBanner tone="error" title="Screening Processing Failed">
          {screening.error_message ??
            'The backend pipeline could not complete inference for this retinal image.'}
        </AlertBanner>
      )}

      {/* Module Tabs */}
      <div className="border-b border-surface-border">
        <nav aria-label="Screening result sections" className="-mb-px flex flex-wrap gap-2 sm:gap-6">
          {[
            { id: 'classification', label: 'DR Classification', icon: Activity },
            { id: 'lesions', label: 'Lesion Visualization', icon: Layers },
            { id: 'gradcam', label: 'Grad-CAM Explainability', icon: Sparkles },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id as DetailTab)}
                className={`inline-flex items-center gap-2 border-b-2 px-1 py-3 text-sm font-medium transition-colors ${
                  isActive
                    ? 'border-brand-navy text-brand-navy'
                    : 'border-transparent text-ink-muted hover:border-slate-300 hover:text-ink-primary'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {activeTab === 'classification' && (
        <div className="space-y-6">
          <DRClassificationCard classification={screening.classification} />
          <GradeProbabilitiesChart
            probabilities={screening.classification?.grade_probabilities}
            predictedGrade={screening.classification?.predicted_grade}
          />
          <ClinicalInterpretationCard grade={screening.classification?.predicted_grade} />
        </div>
      )}

      {activeTab === 'lesions' && (
        <LesionOverlayViewer
          originalImageUrl={screening.images.original_url}
          segmentation={screening.lesion_segmentation}
        />
      )}

      {activeTab === 'gradcam' && (
        <GradCamViewer
          originalImageUrl={screening.images.original_url}
          gradCam={screening.grad_cam}
          screeningId={screening.screening_id}
          predictedGrade={screening.classification?.predicted_grade}
        />
      )}
    </div>
  );
}
