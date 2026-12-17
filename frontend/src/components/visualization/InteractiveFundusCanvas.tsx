import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ImageOff, Maximize2, Minimize2, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import { useImageZoomPan } from '@/hooks/useImageZoomPan';
import { Button } from '@/components/common/Button';

export interface ImageOverlayLayer {
  id: string;
  src: string;
  alt: string;
  opacity: number;
}

interface SingleViewportProps {
  title?: string;
  baseImageUrl: string | null;
  baseImageAlt: string;
  overlays?: ImageOverlayLayer[];
  zoom: number;
  pan: { x: number; y: number };
  isDragging: boolean;
  highlightedOverlayId?: string | null;
  onWheel: ReturnType<typeof useImageZoomPan>['handleWheel'];
  onPointerDown: ReturnType<typeof useImageZoomPan>['handlePointerDown'];
  onPointerMove: ReturnType<typeof useImageZoomPan>['handlePointerMove'];
  onPointerUp: ReturnType<typeof useImageZoomPan>['handlePointerUp'];
  unavailableMessage?: string;
}

function FundusViewport({
  title,
  baseImageUrl,
  baseImageAlt,
  overlays = [],
  zoom,
  pan,
  isDragging,
  highlightedOverlayId = null,
  onWheel,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  unavailableMessage = 'Image unavailable or URL inaccessible.',
}: SingleViewportProps) {
  const [baseError, setBaseError] = useState(false);
  const [failedOverlays, setFailedOverlays] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setBaseError(false);
    setFailedOverlays({});
  }, [baseImageUrl, overlays]);

  return (
    <div className="flex flex-col">
      {title && (
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {title}
          </span>
        </div>
      )}
      <div
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        className={`relative flex h-80 sm:h-[420px] w-full select-none items-center justify-center overflow-hidden rounded-control border border-slate-800 bg-slate-950 transition-colors duration-[180ms] ease-out hover:border-slate-600 ${
          zoom > 1 ? (isDragging ? 'cursor-grabbing' : 'cursor-grab') : 'cursor-default'
        }`}
      >
        {!baseImageUrl || baseError ? (
          <div className="flex flex-col items-center px-4 text-center text-slate-400">
            <ImageOff className="h-8 w-8 text-slate-500" aria-hidden="true" />
            <p className="mt-2 text-xs font-medium">{unavailableMessage}</p>
          </div>
        ) : (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: 'center center',
            }}
            className="relative flex h-full w-full items-center justify-center"
          >
            <img
              src={baseImageUrl}
              alt={baseImageAlt}
              draggable={false}
              onError={() => setBaseError(true)}
              className="max-h-full max-w-full object-contain"
            />
            {overlays.map((layer) => {
              if (failedOverlays[layer.id]) return null;
              const isHighlighted = Boolean(highlightedOverlayId && layer.id === highlightedOverlayId);
              const isDimmedByOther = Boolean(highlightedOverlayId && layer.id !== highlightedOverlayId);
              const computedOpacity = isHighlighted
                ? Math.min(1, layer.opacity + 0.2)
                : isDimmedByOther
                  ? layer.opacity * 0.45
                  : layer.opacity;
              return (
                <img
                  key={layer.id}
                  src={layer.src}
                  alt={layer.alt}
                  draggable={false}
                  style={{ opacity: computedOpacity }}
                  onError={() =>
                    setFailedOverlays((prev) => ({
                      ...prev,
                      [layer.id]: true,
                    }))
                  }
                  className="pointer-events-none absolute inset-0 m-auto max-h-full max-w-full object-contain transition-opacity duration-[180ms] ease-out motion-reduce:transition-none"
                />
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

interface InteractiveFundusCanvasProps {
  baseImageUrl: string | null;
  baseImageAlt: string;
  overlays?: ImageOverlayLayer[];
  highlightedOverlayId?: string | null;
  viewerVariant?: 'default' | 'gradcam';
  compareWithOriginal?: boolean;
  primaryPaneTitle?: string;
  comparePaneTitle?: string;
  toolbarExtra?: ReactNode;
  unavailableMessage?: string;
}

export function InteractiveFundusCanvas({
  baseImageUrl,
  baseImageAlt,
  overlays = [],
  highlightedOverlayId = null,
  viewerVariant = 'default',
  compareWithOriginal = false,
  primaryPaneTitle = 'Annotated / Overlay View',
  comparePaneTitle = 'Original Retinal Image',
  toolbarExtra,
  unavailableMessage,
}: InteractiveFundusCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const {
    zoom,
    pan,
    isDragging,
    canZoomIn,
    canZoomOut,
    zoomIn,
    zoomOut,
    resetView,
    handleWheel,
    handlePointerDown,
    handlePointerMove,
    handlePointerUp,
  } = useImageZoomPan();

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const toggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement && containerRef.current?.requestFullscreen) {
        await containerRef.current.requestFullscreen();
      } else if (document.fullscreenElement && document.exitFullscreen) {
        await document.exitFullscreen();
      }
    } catch {
      // Fullscreen may be restricted in embedded/headless environments
    }
  };

  return (
    <div
      ref={containerRef}
      className={`group/viewer ${
        viewerVariant === 'gradcam' ? 'image-viewer-gradcam' : 'image-viewer'
      } rounded-card border border-surface-border bg-white p-4 shadow-card motion-reduce:transition-none ${
        isFullscreen ? 'flex h-screen flex-col justify-center bg-slate-900 p-6' : ''
      }`}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 opacity-90 transition-opacity duration-[180ms] ease-out group-hover/viewer:opacity-100 focus-within:opacity-100 hover:opacity-100">
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            variant="outline"
            size="sm"
            onClick={zoomIn}
            disabled={!canZoomIn}
            aria-label="Zoom in"
            title="Zoom in (up to 500%)"
            iconLeft={<ZoomIn className="h-3.5 w-3.5" />}
          >
            Zoom In
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={zoomOut}
            disabled={!canZoomOut}
            aria-label="Zoom out"
            title="Zoom out"
            iconLeft={<ZoomOut className="h-3.5 w-3.5" />}
          >
            Zoom Out
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={resetView}
            aria-label="Reset zoom and pan"
            title="Reset zoom and pan to 100%"
            iconLeft={<RotateCcw className="h-3.5 w-3.5" />}
          >
            Reset ({Math.round(zoom * 100)}%)
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={toggleFullscreen}
            aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
            title={isFullscreen ? 'Exit fullscreen view' : 'Open fullscreen view'}
            iconLeft={
              isFullscreen ? (
                <Minimize2 className="h-3.5 w-3.5" />
              ) : (
                <Maximize2 className="h-3.5 w-3.5" />
              )
            }
          >
            {isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
          </Button>
        </div>

        {toolbarExtra && <div className="flex flex-wrap items-center gap-2">{toolbarExtra}</div>}
      </div>

      <div className={compareWithOriginal ? 'grid gap-4 md:grid-cols-2' : ''}>
        {compareWithOriginal && (
          <FundusViewport
            title={comparePaneTitle}
            baseImageUrl={baseImageUrl}
            baseImageAlt={`${baseImageAlt} (original)`}
            overlays={[]}
            zoom={zoom}
            pan={pan}
            isDragging={isDragging}
            onWheel={handleWheel}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            unavailableMessage={unavailableMessage}
          />
        )}

        <FundusViewport
          title={compareWithOriginal ? primaryPaneTitle : undefined}
          baseImageUrl={baseImageUrl}
          baseImageAlt={baseImageAlt}
          overlays={overlays}
          highlightedOverlayId={highlightedOverlayId}
          zoom={zoom}
          pan={pan}
          isDragging={isDragging}
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          unavailableMessage={unavailableMessage}
        />
      </div>

      <p className="mt-2.5 text-xs text-ink-muted">
        Scroll wheel or toolbar buttons to zoom (100%–500%). Drag across the image while zoomed to pan.
      </p>
    </div>
  );
}
