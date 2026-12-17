import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import type { GradCamResult, LesionSegmentationResult } from '@/types/screening';
import { DRClassificationCard } from '@/components/screening/DRClassificationCard';
import { LesionOverlayViewer } from '@/components/visualization/LesionOverlayViewer';
import { GradCamViewer } from '@/components/visualization/GradCamViewer';

function renderWithQuery(ui: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>);
}

describe('AI Results & Visualization Components', () => {
  it('renders DR classification grade, presence, confidence, and uncertainty', () => {
    render(
      <DRClassificationCard
        classification={{
          predicted_grade: 2,
          severity_label: 'Moderate DR',
          dr_present: true,
          confidence: 0.84,
          uncertainty: 0.16,
          model_version: 'efficientnet-b3-v1.0.0',
          grade_probabilities: { 0: 0.03, 1: 0.08, 2: 0.84, 3: 0.04, 4: 0.01 },
        }}
      />,
    );

    expect(screen.getByText('Moderate DR')).toBeInTheDocument();
    expect(screen.getByText('DR Detected (Positive)')).toBeInTheDocument();
    expect(screen.getByText('84.0%')).toBeInTheDocument();
    expect(screen.getByText('16.0%')).toBeInTheDocument();
  });

  it('renders lesion overlays when available, indicates unavailable classes, and supports zoom/reset', async () => {
    const user = userEvent.setup();
    const segmentation: LesionSegmentationResult = {
      model_version: 'unet-v1.0',
      combined_overlay_url: '/masks/combined.png',
      classes: {
        microaneurysms: {
          lesion_class: 'microaneurysms',
          available: true,
          detected: true,
          coverage_percent: 0.42,
          mask_url: '/masks/ma.png',
        },
        hemorrhages: {
          lesion_class: 'hemorrhages',
          available: false,
          detected: null,
          mask_url: null,
        },
        hard_exudates: {
          lesion_class: 'hard_exudates',
          available: true,
          detected: false,
          mask_url: '/masks/he.png',
        },
        soft_exudates: {
          lesion_class: 'soft_exudates',
          available: false,
          detected: null,
          mask_url: null,
        },
      },
    };

    renderWithQuery(
      <LesionOverlayViewer originalImageUrl="/sample.png" segmentation={segmentation} />,
    );

    expect(screen.getByAltText('Microaneurysms segmentation mask')).toBeInTheDocument();
    expect(screen.getAllByText('Unavailable').length).toBeGreaterThanOrEqual(2);

    await user.click(screen.getByRole('button', { name: /Zoom in/i }));
    expect(screen.getByRole('button', { name: /Reset zoom and pan/i })).toHaveTextContent('150%');

    await user.click(screen.getByRole('button', { name: /Reset zoom and pan/i }));
    expect(screen.getByRole('button', { name: /Reset zoom and pan/i })).toHaveTextContent('100%');
  });

  it('renders Grad-CAM viewer with mode switches and non-diagnostic distinction notice', async () => {
    const user = userEvent.setup();
    const gradCam: GradCamResult = {
      available: true,
      heatmap_url: '/gradcam/heatmap.png',
      overlay_url: '/gradcam/overlay.png',
      target_layer: 'top_conv',
      model_version: 'efficientnet-b3-v1.0.0',
    };

    renderWithQuery(<GradCamViewer originalImageUrl="/sample.png" gradCam={gradCam} />);

    expect(screen.getByAltText('Grad-CAM classification attention heatmap')).toBeInTheDocument();
    expect(
      screen.getByText(/Grad-CAM is not a clinically validated lesion detector/i),
    ).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Side-by-Side/i }));
    expect(screen.getByText('Original Retinal Image')).toBeInTheDocument();
    expect(screen.getByText('Grad-CAM Overlay')).toBeInTheDocument();
  });
});
