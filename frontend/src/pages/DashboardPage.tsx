import { Link } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FolderKanban,
  PlusCircle,
} from 'lucide-react';
import { useScreeningsList } from '@/hooks/useScreeningsList';
import { isMockMode } from '@/services/screeningService';
import { PageHeader } from '@/components/layout/PageHeader';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { AlertBanner } from '@/components/common/AlertBanner';
import { CardSkeleton } from '@/components/common/LoadingSkeleton';
import { StatCard } from '@/components/dashboard/StatCard';
import { SeverityDistributionChart } from '@/components/dashboard/SeverityDistributionChart';
import { RecentScreeningsTable } from '@/components/dashboard/RecentScreeningsTable';
import { RecentActivityFeed } from '@/components/dashboard/RecentActivityFeed';

export function DashboardPage() {
  const { data, isLoading, isError, error } = useScreeningsList({ page: 1, page_size: 6 });

  const totalRecords = data?.total ?? 0;
  const completedCount = data?.status_counts.completed ?? 0;
  const activeCount = (data?.status_counts.queued ?? 0) + (data?.status_counts.processing ?? 0);
  const severeOrPdrCount =
    (data?.grade_distribution[3] ?? 0) + (data?.grade_distribution[4] ?? 0);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Screening Dashboard"
        description="Overview of diabetic retinopathy screening records, severity grade distribution, and pipeline status."
        badge={isMockMode ? <Badge tone="warning">Sample Data (Dev Mode)</Badge> : undefined}
        actions={
          <Link to="/screenings/new">
            <Button iconLeft={<PlusCircle className="h-4 w-4" />}>Quick Upload Screening</Button>
          </Link>
        }
      />

      {isMockMode && (
        <AlertBanner tone="info" title="Isolated Development Sample Dataset Active">
          Records shown below originate from the isolated development mock service (`VITE_USE_MOCK_API=true`) and will automatically be replaced when connected to your FastAPI backend.
        </AlertBanner>
      )}

      {isError && (
        <AlertBanner tone="error" title="Unable to Load Dashboard Data">
          {(error as { message?: string })?.message ??
            'Failed to retrieve screening summary from the backend API.'}
        </AlertBanner>
      )}

      {isLoading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <CardSkeleton rows={2} />
          <CardSkeleton rows={2} />
          <CardSkeleton rows={2} />
          <CardSkeleton rows={2} />
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="Total Screening Records"
            value={totalRecords}
            helper="All recorded submissions"
            icon={<FolderKanban className="h-5 w-5" aria-hidden="true" />}
            accent="navy"
          />
          <StatCard
            label="Completed Screenings"
            value={completedCount}
            helper="Graded & ready for review"
            icon={<CheckCircle2 className="h-5 w-5" aria-hidden="true" />}
            accent="teal"
          />
          <StatCard
            label="Active / In Queue"
            value={activeCount}
            helper="Queued or processing"
            icon={<Activity className="h-5 w-5" aria-hidden="true" />}
            accent="blue"
          />
          <StatCard
            label="Severe / PDR Flagged"
            value={severeOrPdrCount}
            helper="Grades 3 & 4 requiring review"
            icon={<AlertTriangle className="h-5 w-5" aria-hidden="true" />}
            accent="amber"
          />
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <SeverityDistributionChart distribution={data?.grade_distribution} />
        </div>
        <div className="lg:col-span-5">
          <RecentActivityFeed items={(data?.items ?? []).slice(0, 5)} />
        </div>
      </div>

      <RecentScreeningsTable items={data?.items ?? []} />
    </div>
  );
}
