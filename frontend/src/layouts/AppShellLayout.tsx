import { useState } from 'react';
import { Outlet } from 'react-router-dom';
import { Sidebar } from '@/components/layout/Sidebar';
import { TopBar } from '@/components/layout/TopBar';
import { ResearchDisclaimer } from '@/components/common/ResearchDisclaimer';
import { ErrorBoundary } from '@/components/common/ErrorBoundary';

export function AppShellLayout() {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-surface-bg text-ink-primary">
      <Sidebar mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)} />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar onOpenMobileNav={() => setMobileOpen(true)} />

        <main className="w-full flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div className="no-print mb-5">
            <ResearchDisclaimer compact />
          </div>
          <ErrorBoundary>
            <Outlet />
          </ErrorBoundary>
        </main>
      </div>
    </div>
  );
}
