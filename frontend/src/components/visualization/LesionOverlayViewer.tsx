import { useMemo, useState } from 'react';
import { Columns2, Eye, Layers } from 'lucide-react';
import type { LesionClassKey, LesionSegmentationResult } from '@/types/screening';
import {
  LESION_CARD_CLASS,
  LESION_CLASS_METADATA,
  LESION_CLASS_ORDER,
  TOOLTIP_DEFINITIONS,
} from '@/utils/drMetadata';
import { clampOpacity } from '@/utils/formatters';
import { AlertBanner } from '@/components/common/AlertBanner';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { Card, CardHeader } from '@/components/common/Card';
import { Tooltip } from '@/components/common/Tooltip';
import { InteractiveFundusCanvas, type ImageOverlayLayer } from './InteractiveFundusCanvas';

interface LesionOverlayViewerProps {
  originalImageUrl: string | null;
  segmentation: LesionSegmentationResult | null;
}

export function LesionOverlayViewer({
  originalImageUrl,
  segmentation,
}: LesionOverlayViewerProps) {
  const [visibleClasses, setVisibleClasses] = useState<Record<LesionClassKey, boolean>>({
    microaneurysms: true,
    hemorrhages: true,
    hard_exudates: true,
    soft_exudates: true,
  });
  const [useCombinedMask, setUseCombinedMask] = useState(false);
  const [showAllOverlays, setShowAllOverlays] = useState(true);
  const [compareMode, setCompareMode] = useState(false);
  const [opacity, setOpacity] = useState(0.75);
  const [hoveredLesion, setHoveredLesion] = useState<LesionClassKey | null>(null);

  const toggleClass = (key: LesionClassKey) => {
    setUseCombinedMask(false);
    setVisibleClasses((prev) => ({
      ...prev,
      [key]: !prev[key],
    }));
  };

  const activeOverlays: ImageOverlayLayer[] = useMemo(() => {
    if (!showAllOverlays || !segmentation) return [];

    if (useCombinedMask && segmentation.combined_overlay_url) {
      return [
        {
          id: 'combined-lesions',
          src: segmentation.combined_overlay_url,
          alt: 'Combined retinal lesion segmentation overlay',
          opacity: clampOpacity(opacity),
        },
      ];
    }

    const layers: ImageOverlayLayer[] = [];
    for (const key of LESION_CLASS_ORDER) {
      const cls = segmentation.classes?.[key];
      if (visibleClasses[key] && cls?.available && cls.mask_url) {
        layers.push({
          id: key,
          src: cls.mask_url,
          alt: `${LESION_CLASS_METADATA[key].label} segmentation mask`,
          opacity: clampOpacity(opacity),
        });
      }
    }
    return layers;
  }, [opacity, segmentation, showAllOverlays, useCombinedMask, visibleClasses]);

  const anyMaskAvailable = useMemo(() => {
    if (!segmentation) return false;
    if (segmentation.combined_overlay_url) return true;
    return LESION_CLASS_ORDER.some(
      (key) => segmentation.classes?.[key]?.available && Boolean(segmentation.classes?.[key]?.mask_url),
    );
  }, [segmentation]);

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-8">
        {!anyMaskAvailable && (
          <AlertBanner tone="warning" title="Segmentation Mask Layers Unavailable">
            No U-Net lesion mask URLs were returned for this screening record. Displaying the original retinal image only; RetinaAI never draws artificial lesion masks.
          </AlertBanner>
        )}

        <InteractiveFundusCanvas
          baseImageUrl={originalImageUrl}
          baseImageAlt="Retinal fundus image for lesion localization"
          overlays={activeOverlays}
          highlightedOverlayId={hoveredLesion}
          compareWithOriginal={compareMode}
          primaryPaneTitle={
            showAllOverlays ? 'Fundus + Active Lesion Overlays' : 'Original Image (Overlays Hidden)'
          }
          comparePaneTitle="Original Retinal Image"
          unavailableMessage="Original retinal image is unavailable or its URL has expired."
          toolbarExtra={
            <div className="flex items-center gap-2">
              <Button
                variant={showAllOverlays ? 'secondary' : 'outline'}
                size="sm"
                onClick={() => setShowAllOverlays((prev) => !prev)}
                iconLeft={<Eye className="h-3.5 w-3.5" />}
              >
                {showAllOverlays ? 'Overlays On' : 'Original Only'}
              </Button>
              <Button
                variant={compareMode ? 'secondary' : 'outline'}
                size="sm"
                onClick={() => setCompareMode((prev) => !prev)}
                iconLeft={<Columns2 className="h-3.5 w-3.5" />}
              >
                Compare
              </Button>
            </div>
          }
        />
      </div>

      <div className="space-y-4 lg:col-span-4">
        <Card interactive>
          <CardHeader
            title="Lesion Overlay Controls"
            subtitle={
              segmentation?.model_version
                ? `U-Net: ${segmentation.model_version}`
                : 'U-Net Four-Class Segmentation'
            }
          />

          {/* Opacity Slider */}
          <div className="mt-5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="lesion-opacity-slider" className="font-medium text-ink-secondary">
                Overlay Opacity
              </label>
              <span className="font-mono font-semibold text-brand-navy tabular-nums">
                {Math.round(opacity * 100)}%
              </span>
            </div>
            <input
              id="lesion-opacity-slider"
              type="range"
              min={0}
              max={100}
              value={Math.round(opacity * 100)}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
              className="mt-2 w-full cursor-pointer accent-brand-teal opacity-90 transition-opacity duration-[180ms] hover:opacity-100 focus:opacity-100"
            />
          </div>

          {/* Combined Overlay Mode */}
          <div className="mt-4 flex items-center justify-between rounded-control border border-surface-border bg-surface-subtle p-3 transition-colors duration-[180ms] hover:border-brand-blue/30">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-brand-navy" aria-hidden="true" />
              <div>
                <p className="text-xs font-semibold text-ink-primary">Combined Lesion Overlay</p>
                <p className="text-[11px] text-ink-muted">
                  {segmentation?.combined_overlay_url
                    ? 'Composite backend mask available'
                    : 'Composite mask unavailable'}
                </p>
              </div>
            </div>
            <Button
              size="sm"
              variant={useCombinedMask ? 'primary' : 'outline'}
              disabled={!segmentation?.combined_overlay_url}
              onClick={() => {
                setShowAllOverlays(true);
                setUseCombinedMask((prev) => !prev);
              }}
            >
              {useCombinedMask ? 'Active' : 'Use'}
            </Button>
          </div>

          {/* Individual Lesion Class Toggles */}
          <div className="mt-5 space-y-2.5">
            <p className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              Lesion Classes &amp; Legend
            </p>
            {LESION_CLASS_ORDER.map((key) => {
              const meta = LESION_CLASS_METADATA[key];
              const cls = segmentation?.classes?.[key];
              const isAvailable = Boolean(cls?.available && cls?.mask_url);
              const isChecked = showAllOverlays && !useCombinedMask && visibleClasses[key];
              const isMaskVisible = isAvailable && isChecked;

              return (
                <div
                  key={key}
                  onMouseEnter={() => {
                    if (isMaskVisible) setHoveredLesion(key);
                  }}
                  onMouseLeave={() => setHoveredLesion(null)}
                  onClick={(e) => {
                    if (!isAvailable) return;
                    const target = e.target as HTMLElement;
                    if (target.closest('button, input, label')) return;
                    toggleClass(key);
                  }}
                  className={`lesion-card ${LESION_CARD_CLASS[key]} ${
                    isMaskVisible ? 'lesion-card-active' : ''
                  } flex items-start justify-between gap-3 rounded-control border p-3 ${
                    isAvailable
                      ? 'cursor-pointer border-surface-border bg-white'
                      : 'border-surface-border bg-slate-50/50 opacity-85'
                  }`}
                >
                  <div className="flex min-w-0 flex-1 items-start gap-2.5">
                    <input
                      id={`lesion-toggle-${key}`}
                      type="checkbox"
                      checked={isChecked}
                      disabled={!isAvailable}
                      onChange={() => toggleClass(key)}
                      className="mt-0.5 h-4 w-4 shrink-0 cursor-pointer rounded border-slate-300 text-brand-navy focus:ring-brand-blue disabled:cursor-not-allowed disabled:opacity-50"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className="lesion-indicator h-3 w-3 shrink-0 rounded-sm border border-black/15"
                          style={{ backgroundColor: meta.colorHex }}
                          aria-hidden="true"
                        />
                        <label
                          htmlFor={`lesion-toggle-${key}`}
                          className={`lesion-title text-xs font-semibold text-ink-primary ${
                            isAvailable ? 'cursor-pointer' : 'cursor-not-allowed'
                          }`}
                        >
                          {meta.label}
                        </label>
                        <Tooltip
                          label={`Explain ${meta.label}`}
                          content={meta.description}
                        />
                      </div>
                      <p className="mt-1 text-[11px] leading-snug text-ink-muted">
                        {isAvailable
                          ? cls?.detected === true
                            ? `Detected${
                                cls.coverage_percent !== null && cls.coverage_percent !== undefined
                                  ? ` (${cls.coverage_percent.toFixed(2)}% area)`
                                  : ''
                              }`
                            : cls?.detected === false
                              ? 'Not detected'
                              : 'Mask available'
                          : 'Segmentation output unavailable'}
                      </p>
                    </div>
                  </div>

                  <div className="flex shrink-0 flex-col items-end gap-1">
                    <div className="flex items-center gap-1">
                      <Badge tone={isAvailable ? 'teal' : 'neutral'}>
                        {isAvailable ? 'Available' : 'Unavailable'}
                      </Badge>
                      {!isAvailable && (
                        <Tooltip
                          label={`Why ${meta.label} mask is unavailable`}
                          content={TOOLTIP_DEFINITIONS.unavailableOutput}
                          align="right"
                        />
                      )}
                    </div>
                    {isAvailable && (
                      <span
                        className={`text-[10px] font-medium ${
                          isMaskVisible ? 'text-brand-navy' : 'text-ink-muted'
                        }`}
                      >
                        {isMaskVisible ? 'Overlay Visible' : 'Hidden'}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
      </div>
    </div>
  );
}
