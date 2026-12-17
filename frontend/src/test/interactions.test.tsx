import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { Button } from '@/components/common/Button';
import { Tooltip } from '@/components/common/Tooltip';
import { StatCard } from '@/components/dashboard/StatCard';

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
});
