import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { resolveBackendAssetUrl } from '@/services/api/screeningApi';
import { ScreeningDetailPage } from '@/pages/ScreeningDetailPage';

describe('API Utilities and Screening Status Handling', () => {
  it('resolves relative backend asset URLs while preserving absolute URLs', () => {
    expect(resolveBackendAssetUrl('/static/masks/ma.png')).toMatch(/\/static\/masks\/ma\.png$/);
    expect(resolveBackendAssetUrl('https://cdn.example.org/mask.png')).toBe(
      'https://cdn.example.org/mask.png',
    );
    expect(resolveBackendAssetUrl(null)).toBeNull();
  });

  it('renders active processing banner for queued/processing screenings', async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/screenings/SCR-2026-0098']}>
          <Routes>
            <Route path="/screenings/:screeningId" element={<ScreeningDetailPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    expect(await screen.findByText(/AI Screening In Progress/i)).toBeInTheDocument();
    expect(screen.getByText(/Running U-Net lesion segmentation pipeline/i)).toBeInTheDocument();
  });

  it('renders failed screening status and error message cleanly', async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/screenings/SCR-2026-0099']}>
          <Routes>
            <Route path="/screenings/:screeningId" element={<ScreeningDetailPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    expect(await screen.findByText(/Screening Processing Failed/i)).toBeInTheDocument();
    expect(
      screen.getByText(/excessive motion blur/i),
    ).toBeInTheDocument();
    vi.restoreAllMocks();
  });
});
