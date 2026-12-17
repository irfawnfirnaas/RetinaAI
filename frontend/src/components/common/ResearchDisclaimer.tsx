import { ShieldAlert } from 'lucide-react';
import { RESEARCH_DISCLAIMER_TEXT } from '@/utils/drMetadata';

interface ResearchDisclaimerProps {
  compact?: boolean;
  className?: string;
}

export function ResearchDisclaimer({ compact = false, className = '' }: ResearchDisclaimerProps) {
  if (compact) {
    return (
      <div
        className={`flex items-center gap-2 rounded-control border border-amber-200/80 bg-amber-50/70 px-3 py-2 text-xs text-amber-950 ${className}`}
      >
        <ShieldAlert className="h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
        <span>
          <strong>Research Prototype:</strong> Not a clinically validated diagnostic system. Outputs require qualified clinical evaluation.
        </span>
      </div>
    );
  }

  return (
    <div
      className={`flex items-start gap-3 rounded-card border border-amber-200 bg-amber-50/75 p-4 text-sm text-amber-950 ${className}`}
    >
      <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
      <div>
        <p className="font-semibold">Research Screening Notice &amp; Clinical Limitation</p>
        <p className="mt-1 leading-relaxed text-amber-900">{RESEARCH_DISCLAIMER_TEXT}</p>
      </div>
    </div>
  );
}
