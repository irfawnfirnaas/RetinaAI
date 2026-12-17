import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { Button } from '@/components/common/Button';
import { Tooltip } from '@/components/common/Tooltip';
import { StatCard } from '@/components/dashboard/StatCard';
import { DRClassificationCard } from '@/components/screening/DRClassificationCard';
import { LesionOverlayViewer } from '@/components/visualization/LesionOverlayViewer';
import { GradCamViewer } from '@/components/visualization/GradCamViewer';
import { LESION_CARD_CLASS, SEVERITY_CARD_CLASS } from '@/utils/drMetadata';

describe('Micro-interactions, Hover States, and Accessible Tooltips', () => {
  it('applies enabled micro-interaction classes and keeps disabled buttons un-animated', () => {
    const { rerender } = render(<Button>Submit Screening</Button>);
    const enabledBtn = screen.getByRole('button', { name: /Submit Screening/i });
    expect(enabledBtn.className).toContain('duration-150');
    expect(enabledBtn.className).toContain('enabled:hover:scale-[1.02]');
    expect(enabledBtn.className).toContain('disabled:transform-none');
    expect(enabledBtn.className).toContain('disabled:transition-none');

    rerender(<Button disabled>Submit Screening</Button>);
    const disabledBtn = screen.getByRole('button', { name: /Submit Screening/i });
    expect(disabledBtn).toBeDisabled();
  });

  it('applies 180ms upward lift and shadow enhancement classes on StatCard', () => {
    const { container } = render(
      <StatCard
        label="Total Screening Records"
        value={7}
        icon={<span data-testid="stat-icon" />}
      />,
    );
    const card = container.firstElementChild as HTMLElement;
    expect(card.className).toContain('duration-[180ms]');
    expect(card.className).toContain('hover:-translate-y-0.5');
    expect(card.className).toContain('hover:shadow-elevated');
  });

  it('opens and dismisses Tooltip via hover, keyboard focus, Escape, and click toggle', async () => {
    const user = userEvent.setup();
    render(
      <Tooltip
        label="Explain Grad-CAM"
        content="Grad-CAM highlights classification attention regions."
      />,
    );

    const trigger = screen.getByRole('button', { name: /Explain Grad-CAM/i });
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();

    // Hover open & leave close
    await user.hover(trigger);
    expect(screen.getByRole('tooltip')).toHaveTextContent(
      'Grad-CAM highlights classification attention regions.',
    );
    await user.unhover(trigger);
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();

    // Keyboard focus + Escape close
    fireEvent.focus(trigger);
    expect(screen.getByRole('tooltip')).toBeInTheDocument();
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();

    // Touch/click toggle
    await user.click(trigger);
    expect(screen.getByRole('tooltip')).toBeInTheDocument();
    await user.click(trigger);
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
  });

  it('applies color-coded lesion classes, active states, and Grad-CAM glow container', () => {
    const { container } = render(
      <LesionOverlayViewer
        originalImageUrl="/sample.png"
        segmentation={{
          model_version: 'unet-v1.0',
          combined_overlay_url: '/combined.png',
          classes: {
            microaneurysms: {
              lesion_class: 'microaneurysms',
              available: true,
              detected: true,
              mask_url: '/ma.png',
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
              mask_url: '/ex.png',
            },
            soft_exudates: {
              lesion_class: 'soft_exudates',
              available: false,
              detected: null,
              mask_url: null,
            },
          },
        }}
      />,
    );

    expect(container.querySelector(`.${LESION_CARD_CLASS.microaneurysms}`)).toBeInTheDocument();
    expect(container.querySelector(`.${LESION_CARD_CLASS.hemorrhages}`)).toBeInTheDocument();
    expect(container.querySelector(`.${LESION_CARD_CLASS.hard_exudates}`)).toBeInTheDocument();
    expect(container.querySelector(`.${LESION_CARD_CLASS.soft_exudates}`)).toBeInTheDocument();
    expect(container.querySelector('.image-viewer')).toBeInTheDocument();

    const { container: camContainer } = render(
      <GradCamViewer
        originalImageUrl="/sample.png"
        gradCam={{
          available: true,
          heatmap_url: '/hm.png',
          overlay_url: '/ov.png',
          target_layer: 'conv_head',
          model_version: 'efficientnet-b3-v1.0.0',
        }}
      />,
    );
    expect(camContainer.querySelector('.image-viewer-gradcam')).toBeInTheDocument();
  });

  it('applies grade-specific severity classes and preserves predicted selection', () => {
    const { container } = render(
      <DRClassificationCard
        classification={{
          predicted_grade: 3,
          severity_label: 'Severe DR',
          dr_present: true,
          confidence: 0.78,
          uncertainty: 0.22,
          model_version: 'efficientnet-b3-v1.0.0',
          grade_probabilities: { 0: 0.02, 1: 0.04, 2: 0.1, 3: 0.78, 4: 0.06 },
        }}
      />,
    );

    ([0, 1, 2, 3, 4] as const).forEach((g) => {
      expect(container.querySelector(`.${SEVERITY_CARD_CLASS[g]}`)).toBeInTheDocument();
    });
    expect(container.querySelectorAll('.severity-card-selected').length).toBe(2);
    expect(screen.getByText('Predicted')).toBeInTheDocument();
  });
});
