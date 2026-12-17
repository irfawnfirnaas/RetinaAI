import { useEffect, useMemo, useState } from 'react';
import { Columns2, Info, Sparkles } from 'lucide-react';
import type { DRGrade, GradCamResult } from '@/types/screening';
import { DR_GRADE_METADATA, TOOLTIP_DEFINITIONS } from '@/utils/drMetadata';
import { clampOpacity } from '@/utils/formatters';
import { isMockMode, screeningService } from '@/services/screeningService';
import { AlertBanner } from '@/components/common/AlertBanner';
import { Badge } from '@/components/common/Badge';
import { Card, CardHeader } from '@/components/common/Card';
import { Tooltip } from '@/components/common/Tooltip';
import { InteractiveFundusCanvas, type ImageOverlayLayer } from './InteractiveFundusCanvas';

type GradCamViewMode = 'overlay' | 'heatmap' | 'original' | 'compare';

const DR_GRADES: DRGrade[] = [0, 1, 2, 3, 4];

interface GradCamViewerProps {
  originalImageUrl: string | null;
  gradCam: GradCamResult | null;
  screeningId?: string;
  predictedGrade?: DRGrade | null;
}

export function GradCamViewer({
  originalImageUrl,
  gradCam,
  screeningId,
  predictedGrade,
}: GradCamViewerProps) {
  const [viewMode, setViewMode] = useState<GradCamViewMode>('overlay');
  const [opacity, setOpacity] = useState(0.65);

  const defaultClass: DRGrade = (gradCam?.target_class ?? predictedGrade ?? 0) as DRGrade;
  const [selectedClass, setSelectedClass] = useState<DRGrade>(defaultClass);
  const [classCamCache, setClassCamCache] = useState<Partial<Record<DRGrade, GradCamResult>>>({});
  const [isLoadingClass, setIsLoadingClass] = useState(false);
  const [classError, setClassError] = useState<string | null>(null);

  useEffect(() => {
    setSelectedClass((gradCam?.target_class ?? predictedGrade ?? 0) as DRGrade);
    setClassCamCache({});
    setClassError(null);
  }, [screeningId, gradCam?.target_class, predictedGrade]);

  const activeGradCam = classCamCache[selectedClass] ?? gradCam;
  const hasHeatmap = Boolean(
    activeGradCam?.available && (activeGradCam.heatmap_url || activeGradCam.overlay_url),
  );

  const handleClassChange = async (nextClass: DRGrade) => {
    setSelectedClass(nextClass);
    setClassError(null);
    if (
      !screeningId ||
      isMockMode ||
      nextClass === (gradCam?.target_class ?? predictedGrade) ||
      classCamCache[nextClass]
    ) {
      return;
    }

    setIsLoadingClass(true);
    try {
      const updated = await screeningService.getGradCamForClass(screeningId, nextClass);
      setClassCamCache((prev) => ({ ...prev, [nextClass]: updated }));
    } catch (err) {
      setClassError(
        (err as { message?: string })?.message ??
          `Unable to generate Grad-CAM map for Grade ${nextClass}.`,
      );
    } finally {
      setIsLoadingClass(false);
    }
  };

  const baseUrl = useMemo(() => {
    if (viewMode === 'heatmap') {
      return activeGradCam?.heatmap_url ?? activeGradCam?.overlay_url ?? null;
    }
    return originalImageUrl;
  }, [activeGradCam?.heatmap_url, activeGradCam?.overlay_url, originalImageUrl, viewMode]);

  const overlays: ImageOverlayLayer[] = useMemo(() => {
    if (!hasHeatmap) return [];
    if (viewMode === 'overlay' || viewMode === 'compare') {
      const overlaySrc = activeGradCam?.heatmap_url ?? activeGradCam?.overlay_url;
      if (!overlaySrc) return [];
      return [
        {
          id: `grad-cam-overlay-${selectedClass}`,
          src: overlaySrc,
          alt: 'Grad-CAM classification attention heatmap',
          opacity: clampOpacity(opacity),
        },
      ];
    }
    return [];
  }, [activeGradCam?.heatmap_url, activeGradCam?.overlay_url, hasHeatmap, opacity, selectedClass, viewMode]);

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-8">
        {!hasHeatmap && (
          <AlertBanner tone="warning" title="Grad-CAM Visualization Unavailable">
            {activeGradCam?.unavailable_reason ??
              'Grad-CAM heatmap assets were not returned for this screening record.'}
          </AlertBanner>
        )}

        {classError && (
          <AlertBanner tone="error" title="Class Explanation Unavailable">
            {classError}
          </AlertBanner>
        )}

        <InteractiveFundusCanvas
          baseImageUrl={baseUrl}
          baseImageAlt="Retinal fundus image with Grad-CAM explainability"
          overlays={overlays}
          viewerVariant="gradcam"
          compareWithOriginal={viewMode === 'compare'}
          primaryPaneTitle="Grad-CAM Overlay"
          comparePaneTitle="Original Retinal Image"
          unavailableMessage={
            viewMode === 'heatmap'
              ? 'Grad-CAM heatmap image is unavailable.'
              : 'Original retinal image is unavailable.'
          }
        />
      </div>

      <div className="space-y-4 lg:col-span-4">
        <Card interactive>
          <CardHeader
            title="Grad-CAM Controls"
            titleSuffix={
              <Tooltip
                label="Explain Grad-CAM visualization"
                content={TOOLTIP_DEFINITIONS.gradCam}
              />
            }
            subtitle={
              activeGradCam?.target_layer
                ? `Target Layer: ${activeGradCam.target_layer}`
                : 'EfficientNet-B3 Attention Map'
            }
            action={
              <div className="flex items-center gap-1">
                <Badge tone={hasHeatmap ? 'teal' : 'neutral'}>
                  {isLoadingClass ? 'Generating…' : hasHeatmap ? 'Available' : 'Unavailable'}
                </Badge>
                {!hasHeatmap && (
                  <Tooltip
                    label="Why Grad-CAM output is unavailable"
                    content={TOOLTIP_DEFINITIONS.unavailableOutput}
                    align="right"
                  />
                )}
              </div>
            }
          />

          <div className="mt-4 grid grid-cols-2 gap-2">
            {(
              [
                { id: 'original', label: 'Original' },
                { id: 'heatmap', label: 'Heatmap' },
                { id: 'overlay', label: 'Overlay' },
                { id: 'compare', label: 'Side-by-Side' },
              ] as const
            ).map((mode) => (
              <button
                key={mode.id}
                type="button"
                onClick={() => setViewMode(mode.id)}
                className={`flex items-center justify-center gap-1.5 rounded-control border px-3 py-2 text-xs font-medium transition-[background-color,border-color,color,transform,box-shadow] duration-150 ease-out active:scale-[0.985] motion-reduce:transition-none ${
                  viewMode === mode.id
                    ? 'border-brand-navy bg-brand-navy text-white shadow-sm'
                    : 'border-surface-border bg-white text-ink-secondary hover:border-indigo-400/60 hover:bg-indigo-50/45 hover:text-brand-navy'
                }`}
              >
                {mode.id === 'compare' && <Columns2 className="h-3.5 w-3.5" aria-hidden="true" />}
                {mode.id === 'overlay' && <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />}
                <span>{mode.label}</span>
              </button>
            ))}
          </div>

          {screeningId && !isMockMode && hasHeatmap && (
            <div className="mt-4">
              <label
                htmlFor="gradcam-target-class"
                className="block text-xs font-medium text-ink-secondary"
              >
                Target Class Explanation
              </label>
              <select
                id="gradcam-target-class"
                disabled={isLoadingClass}
                value={selectedClass}
                onChange={(e) => void handleClassChange(Number(e.target.value) as DRGrade)}
                className="mt-1.5 w-full rounded-control border border-surface-border bg-white px-2.5 py-2 text-xs font-medium text-brand-navy transition-colors focus:border-brand-blue focus:outline-none disabled:opacity-60"
              >
                {DR_GRADES.map((g) => (
                  <option key={g} value={g}>
                    {DR_GRADE_METADATA[g].shortLabel}
                    {predictedGrade === g ? ' (Predicted)' : ''}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="mt-5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="gradcam-opacity-slider" className="font-medium text-ink-secondary">
                Heatmap Overlay Opacity
              </label>
              <span className="font-mono font-semibold text-brand-navy tabular-nums">
                {Math.round(opacity * 100)}%
              </span>
            </div>
            <input
              id="gradcam-opacity-slider"
              type="range"
              min={0}
              max={100}
              disabled={viewMode === 'original' || viewMode === 'heatmap' || !hasHeatmap}
              value={Math.round(opacity * 100)}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
              className="mt-2 w-full cursor-pointer accent-brand-teal opacity-90 transition-opacity duration-[180ms] hover:opacity-100 focus:opacity-100 disabled:cursor-not-allowed disabled:opacity-45"
            />
          </div>
        </Card>

        <Card interactive>
          <div className="flex items-start gap-2.5">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-brand-blue" aria-hidden="true" />
            <div className="text-xs leading-relaxed text-ink-secondary">
              <p className="font-semibold text-brand-navy">About Grad-CAM Explainability</p>
              <p className="mt-1.5">
                Gradient-weighted Class Activation Mapping (Grad-CAM) highlights spatial image regions that contributed most strongly to EfficientNet-B3&apos;s DR severity classification score.
              </p>
              <p className="mt-2 font-medium text-ink-primary">
                Classification Explainability vs. Lesion Segmentation:
              </p>
              <p className="mt-1">
                Grad-CAM reflects coarse classifier feature attribution rather than pixel-accurate anatomical boundaries. Use the U-Net Lesion Visualization tab for segmented lesion masks. Grad-CAM is not a clinically validated lesion detector.
              </p>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
