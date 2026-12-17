import { Link } from 'react-router-dom';
import { Activity, Menu, PlusCircle } from 'lucide-react';
import { useHealthCheck } from '@/hooks/useHealthCheck';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';

interface TopBarProps {
  onOpenMobileNav: () => void;
}

export function TopBar({ onOpenMobileNav }: TopBarProps) {
  const { data: health } = useHealthCheck();

  const renderConnectionBadge = () => {
    if (!health) {
      return <Badge tone="neutral">Checking service…</Badge>;
    }
    if (health.mode === 'mock') {
      return (
        <Badge tone="warning">
          <Activity className="h-3 w-3" aria-hidden="true" />
          <span>Sample Data Mode</span>
        </Badge>
      );
    }
    if (health.status === 'healthy') {
      return (
        <Badge tone="success">
          <Activity className="h-3 w-3" aria-hidden="true" />
          <span>API Connected</span>
        </Badge>
      );
    }
    return (
      <Badge tone="critical">
        <Activity className="h-3 w-3" aria-hidden="true" />
        <span>Backend Offline</span>
      </Badge>
    );
  };

  return (
    <header className="no-print sticky top-0 z-30 flex h-16 items-center justify-between border-b border-surface-border bg-white/95 px-4 backdrop-blur-sm sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileNav}
          className="rounded-control border border-surface-border p-2 text-ink-secondary hover:bg-surface-subtle lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="hidden sm:flex sm:items-center sm:gap-2.5">
          <span className="text-xs font-medium uppercase tracking-wider text-ink-muted">
            DR Screening &amp; Lesion Analysis
          </span>
        </div>
      </div>

      <div className="flex items-center gap-3">
        {renderConnectionBadge()}
        <Link to="/screenings/new">
          <Button size="sm" iconLeft={<PlusCircle className="h-4 w-4" />}>
            <span className="hidden sm:inline">New Screening</span>
            <span className="sm:hidden">Upload</span>
          </Button>
        </Link>
      </div>
    </header>
  );
}
