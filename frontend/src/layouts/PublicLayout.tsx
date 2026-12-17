import { useState } from 'react';
import { Link, Outlet } from 'react-router-dom';
import { Menu, X } from 'lucide-react';
import { BrandLogo } from '@/components/layout/BrandLogo';
import { Button } from '@/components/common/Button';
import { RESEARCH_DISCLAIMER_TEXT } from '@/utils/drMetadata';

export function PublicLayout() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <div className="flex min-h-screen flex-col bg-surface-bg text-ink-primary">
      <header className="sticky top-0 z-40 border-b border-surface-border bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <BrandLogo to="/" />

          <nav aria-label="Landing navigation" className="hidden items-center gap-7 lg:flex">
            <a href="/#overview" className="text-sm font-medium text-ink-secondary hover:text-brand-navy">
              Overview
            </a>
            <a href="/#severity-scale" className="text-sm font-medium text-ink-secondary hover:text-brand-navy">
              DR Grades
            </a>
            <a href="/#lesion-classes" className="text-sm font-medium text-ink-secondary hover:text-brand-navy">
              Lesion Classes
            </a>
            <a href="/#architecture" className="text-sm font-medium text-ink-secondary hover:text-brand-navy">
              Architecture
            </a>
            <Link to="/dashboard" className="text-sm font-medium text-ink-secondary hover:text-brand-navy">
              Dashboard
            </Link>
          </nav>

          <div className="hidden items-center gap-3 lg:flex">
            <Link to="/about">
              <Button variant="ghost" size="sm">
                System Docs
              </Button>
            </Link>
            <Link to="/screenings/new">
              <Button size="sm">Start Screening</Button>
            </Link>
          </div>

          <button
            type="button"
            onClick={() => setMenuOpen((prev) => !prev)}
            className="rounded-control border border-surface-border p-2 text-ink-secondary lg:hidden"
            aria-label={menuOpen ? 'Close menu' : 'Open menu'}
          >
            {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {menuOpen && (
          <div className="border-t border-surface-border bg-white px-4 py-4 lg:hidden">
            <div className="flex flex-col space-y-3">
              <a
                href="/#overview"
                onClick={() => setMenuOpen(false)}
                className="text-sm font-medium text-ink-secondary"
              >
                Overview
              </a>
              <a
                href="/#severity-scale"
                onClick={() => setMenuOpen(false)}
                className="text-sm font-medium text-ink-secondary"
              >
                DR Grades
              </a>
              <a
                href="/#lesion-classes"
                onClick={() => setMenuOpen(false)}
                className="text-sm font-medium text-ink-secondary"
              >
                Lesion Classes
              </a>
              <a
                href="/#architecture"
                onClick={() => setMenuOpen(false)}
                className="text-sm font-medium text-ink-secondary"
              >
                Architecture
              </a>
              <Link
                to="/dashboard"
                onClick={() => setMenuOpen(false)}
                className="text-sm font-medium text-ink-secondary"
              >
                Dashboard
              </Link>
              <Link to="/screenings/new" onClick={() => setMenuOpen(false)}>
                <Button className="w-full">Start Screening</Button>
              </Link>
            </div>
          </div>
        )}
      </header>

      <main className="flex-1">
        <Outlet />
      </main>

      <footer className="border-t border-surface-border bg-brand-navy text-slate-300">
        <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
          <div className="grid gap-8 md:grid-cols-3">
            <div>
              <BrandLogo to="/" inverted />
              <p className="mt-3 text-xs leading-relaxed text-slate-400">
                An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading and Retinal Lesion Localization.
              </p>
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-white">Application</p>
              <ul className="mt-3 space-y-2 text-sm">
                <li>
                  <Link to="/dashboard" className="hover:text-white">
                    Research Dashboard
                  </Link>
                </li>
                <li>
                  <Link to="/screenings/new" className="hover:text-white">
                    New Fundus Screening
                  </Link>
                </li>
                <li>
                  <Link to="/history" className="hover:text-white">
                    Screening History
                  </Link>
                </li>
                <li>
                  <Link to="/about" className="hover:text-white">
                    AI Architecture &amp; Ethics
                  </Link>
                </li>
              </ul>
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-white">Research Disclaimer</p>
              <p className="mt-3 text-xs leading-relaxed text-slate-400">{RESEARCH_DISCLAIMER_TEXT}</p>
            </div>
          </div>
          <div className="mt-8 border-t border-white/10 pt-6 text-xs text-slate-400 sm:flex sm:items-center sm:justify-between">
            <p>RetinaAI Academic Research Prototype</p>
            <p className="mt-2 sm:mt-0">EfficientNet-B3 · U-Net · Grad-CAM</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
