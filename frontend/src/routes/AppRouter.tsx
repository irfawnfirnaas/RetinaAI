import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { PublicLayout } from '@/layouts/PublicLayout';
import { AppShellLayout } from '@/layouts/AppShellLayout';
import { LandingPage } from '@/pages/LandingPage';
import { DashboardPage } from '@/pages/DashboardPage';
import { NewScreeningPage } from '@/pages/NewScreeningPage';
import { ScreeningDetailPage } from '@/pages/ScreeningDetailPage';
import { ScreeningHistoryPage } from '@/pages/ScreeningHistoryPage';
import { ReportPage } from '@/pages/ReportPage';
import { AboutPage } from '@/pages/AboutPage';
import { NotFoundPage } from '@/pages/NotFoundPage';

export function AppRouter() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<PublicLayout />}>
          <Route path="/" element={<LandingPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>

        <Route element={<AppShellLayout />}>
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/screenings" element={<Navigate to="/history" replace />} />
          <Route path="/screenings/new" element={<NewScreeningPage />} />
          <Route path="/screenings/:screeningId" element={<ScreeningDetailPage />} />
          <Route path="/history" element={<ScreeningHistoryPage />} />
          <Route path="/reports" element={<ReportPage />} />
          <Route path="/reports/:screeningId" element={<ReportPage />} />
          <Route path="/about" element={<AboutPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
