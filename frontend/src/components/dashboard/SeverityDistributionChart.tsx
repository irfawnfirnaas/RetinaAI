import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { DRGrade } from '@/types/screening';
import { DR_GRADE_METADATA, TOOLTIP_DEFINITIONS } from '@/utils/drMetadata';
import { Card, CardHeader } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';
import { Tooltip } from '@/components/common/Tooltip';

interface SeverityDistributionChartProps {
  distribution: Record<DRGrade, number> | undefined;
}

const GRADES: DRGrade[] = [0, 1, 2, 3, 4];

export function SeverityDistributionChart({ distribution }: SeverityDistributionChartProps) {
  const data = GRADES.map((grade) => ({
    grade: `G${grade}`,
    label: DR_GRADE_METADATA[grade].label,
    count: distribution?.[grade] ?? 0,
    color: DR_GRADE_METADATA[grade].chartColor,
  }));

  const totalCount = data.reduce((sum, d) => sum + d.count, 0);

  return (
    <Card interactive>
      <CardHeader
        title="DR Severity Distribution"
        titleSuffix={
          <Tooltip
            label="Explain DR severity scale"
            content={TOOLTIP_DEFINITIONS.drSeverity}
          />
        }
        subtitle="Distribution of completed screenings across the 5-stage grading scale"
      />
      <div className="mt-5 h-64 w-full">
        {totalCount === 0 ? (
          <EmptyState
            title="No Graded Screenings Yet"
            description="Completed DR severity classifications will populate this chart."
            className="h-full py-6"
          />
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 8, right: 16, left: -16, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis
                dataKey="label"
                interval={0}
                tick={{ fill: '#475569', fontSize: 11 }}
                axisLine={{ stroke: '#CBD5E1' }}
                tickLine={false}
              />
              <YAxis
                allowDecimals={false}
                tick={{ fill: '#475569', fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />
              <RechartsTooltip
                cursor={{ fill: 'rgba(29, 91, 155, 0.06)' }}
                contentStyle={{
                  borderRadius: '10px',
                  borderColor: '#CBD5E1',
                  backgroundColor: '#FFFFFF',
                  fontSize: '12px',
                  boxShadow: '0 8px 20px -4px rgba(15, 41, 66, 0.14)',
                }}
                labelStyle={{ fontWeight: 600, color: '#0F2942' }}
                formatter={(value: number) => [`${value} screening${value === 1 ? '' : 's'}`, 'Count']}
              />
              <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={48}>
                {data.map((entry) => (
                  <Cell key={entry.grade} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>
    </Card>
  );
}
