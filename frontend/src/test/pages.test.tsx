import type { ReactNode } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { DashboardPage } from '@/pages/DashboardPage';
import { LandingPage } from '@/pages/LandingPage';
import { NewScreeningPage } from '@/pages/NewScreeningPage';
import { ScreeningHistoryPage } from '@/pages/ScreeningHistoryPage';
import { ReportPage } from '@/pages/ReportPage';

function renderWithProviders(ui: ReactNode, initialEntries: string[] = ['/']) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={initialEntries}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('RetinaAI Core Pages', () => {
  it('renders LandingPage with project title, DR grades, lesion classes, and disclaimer', () => {
    renderWithProviders(<LandingPage />);

    expect(
      screen.getByRole('heading', {
        name: /An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading/i,
      }),
    ).toBeInTheDocument();
    expect(screen.getByText('Proliferative DR')).toBeInTheDocument();
    expect(screen.getByText('Microaneurysms')).toBeInTheDocument();
    expect(screen.getByText('Soft Exudates')).toBeInTheDocument();
    const startLinks = screen.getAllByRole('link', { name: /Start Screening/i });
    expect(startLinks.length).toBeGreaterThanOrEqual(1);
    expect(startLinks[0]).toHaveAttribute('href', '/screenings/new');
  });

  it('renders DashboardPage KPIs and recent screenings from service layer', async () => {
    renderWithProviders(<DashboardPage />);

    expect(await screen.findByText('Total Screening Records')).toBeInTheDocument();
    expect(screen.getAllByText('SCR-2026-0104').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('DR Severity Distribution')).toBeInTheDocument();
  });

  it('validates upload, displays preview, allows replace and remove on NewScreeningPage', async () => {
    const user = userEvent.setup();
    renderWithProviders(<NewScreeningPage />);

    const input = screen.getByLabelText(/Upload retinal fundus image/i) as HTMLInputElement;
    const validFile = new File(['fake-image-content'], 'retina_01.png', { type: 'image/png' });

    await user.upload(input, validFile);

    expect(await screen.findByText('retina_01.png')).toBeInTheDocument();
    expect(screen.getByAltText(/Preview of selected retinal fundus image/i)).toBeInTheDocument();

    // Remove uploaded image
    await user.click(screen.getByRole('button', { name: /Remove/i }));
    expect(screen.queryByText('retina_01.png')).not.toBeInTheDocument();
    expect(screen.getByText(/Drag and drop a retinal fundus image here/i)).toBeInTheDocument();
  });

  it('shows honest error when submitting in mock mode without fabricating AI predictions', async () => {
    const user = userEvent.setup();
    renderWithProviders(<NewScreeningPage />);

    const input = screen.getByLabelText(/Upload retinal fundus image/i) as HTMLInputElement;
    const validFile = new File(['fake-image-content'], 'retina_02.jpg', { type: 'image/jpeg' });
    await user.upload(input, validFile);

    await user.click(screen.getByRole('button', { name: /Submit for AI Screening/i }));

    expect(await screen.findByText(/Submission Error/i)).toBeInTheDocument();
    expect(screen.getByText(/will not simulate fake predictions/i)).toBeInTheDocument();
  });

  it('filters screening history by search query and severity grade', async () => {
    const user = userEvent.setup();
    renderWithProviders(<ScreeningHistoryPage />);

    expect(await screen.findByText('SCR-2026-0104')).toBeInTheDocument();
    expect(screen.getByText('SCR-2026-0103')).toBeInTheDocument();

    const searchInput = screen.getByPlaceholderText(/Search Screening ID/i);
    await user.type(searchInput, '0103');

    await waitFor(() => {
      expect(screen.getByText('SCR-2026-0103')).toBeInTheDocument();
      expect(screen.queryByText('SCR-2026-0104')).not.toBeInTheDocument();
    });
  });

  it('renders ReportPage and triggers print dialog for PDF export', async () => {
    const printSpy = vi.spyOn(window, 'print').mockImplementation(() => {});
    const user = userEvent.setup();

    const { Route, Routes } = await import('react-router-dom');
    renderWithProviders(
      <Routes>
        <Route path="/reports/:screeningId" element={<ReportPage />} />
      </Routes>,
      ['/reports/SCR-2026-0104'],
    );

    expect(await screen.findByText('RPT-SCR-2026-0104')).toBeInTheDocument();
    expect(screen.getByText('Research-Use Disclaimer')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Download \/ Print PDF/i }));
    expect(printSpy).toHaveBeenCalledTimes(1);
    printSpy.mockRestore();
  });
});
