import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { Button } from '@/components/common/Button';

export function NotFoundPage() {
  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center px-4 text-center">
      <p className="font-mono text-sm font-semibold text-brand-teal">404</p>
      <h1 className="mt-2 text-2xl font-bold text-brand-navy">Page Not Found</h1>
      <p className="mt-2 max-w-md text-sm text-ink-muted">
        The requested RetinaAI route does not exist or may have moved.
      </p>
      <div className="mt-6 flex gap-3">
        <Link to="/">
          <Button variant="outline" iconLeft={<ArrowLeft className="h-4 w-4" />}>
            Landing Page
          </Button>
        </Link>
        <Link to="/dashboard">
          <Button>Go to Dashboard</Button>
        </Link>
      </div>
    </div>
  );
}
