import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { DRGrade, GradeProbabilities } from '@/types/screening';
import { DR_GRADE_METADATA } from '@/utils/drMetadata';
import { Card, CardHeader } from '@/components/common/Card';
import { EmptyState } from '@/components/common/EmptyState';

interface GradeProbabilitiesChartProps {
  probabilities: GradeProbabilities | null | undefined;
  predictedGrade: DRGrade | null | undefined;
}

const GRADES: DRGrade[] = [0, 1, 2, 3, 4];

export function GradeProbabilitiesChart({
  probabilities,
  predictedGrade,
}: GradeProbabilitiesChartProps) {
  if (!probabilities) {
    return (
      <Card>
        <CardHeader title="Five-Grade Prediction Probabilities" />
        <EmptyState
          title="Probability Distribution Unavailable"
          description="Per-grade probabilities were not returned by the backend for this screening."
          className="mt-4 py-8"
        />
      </Card>
    );
  }

  const data = GRADES.map((grade) => {
    const raw = probabilities[grade] ?? 0;
    const pct = raw <= 1 ? Number((raw * 100).toFixed(1)) : Number(raw.toFixed(1));
    return {
      grade,
      name: `Grade ${grade}: ${DR_GRADE_METADATA[grade].label}`,
      percent: pct,
      color: DR_GRADE_METADATA[grade].chartColor,
      isPredicted: grade === predictedGrade,
    };
  });

  return (
    <Card interactive>
      <CardHeader
        title="Five-Grade Prediction Probabilities"
        subtitle="Class probability distribution across all diabetic retinopathy grades"
      />

      <div className="mt-4 h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 28, left: 20, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 100]}
              unit="%"
              tick={{ fill: '#475569', fontSize: 12 }}
              axisLine={{ stroke: '#CBD5E1' }}
            />
            <YAxis
              type="category"
              dataKey="name"
              width={165}
              tick={{ fill: '#1E293B', fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ fill: 'rgba(29, 91, 155, 0.06)' }}
              formatter={(value: number) => [`${value}%`, 'Probability']}
              contentStyle={{
                borderRadius: '10px',
                borderColor: '#CBD5E1',
                backgroundColor: '#FFFFFF',
                boxShadow: '0 8px 20px -4px rgba(15, 41, 66, 0.14)',
                fontSize: '12px',
              }}
              labelStyle={{ fontWeight: 600, color: '#0F2942' }}
            />
            <Bar dataKey="percent" radius={[0, 6, 6, 0]} maxBarSize={26}>
              {data.map((entry) => (
                <Cell
                  key={entry.grade}
                  fill={entry.color}
                  fillOpacity={entry.isPredicted ? 1 : 0.45}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}
