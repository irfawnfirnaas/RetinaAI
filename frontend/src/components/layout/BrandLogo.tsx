import { Link } from 'react-router-dom';

interface BrandLogoProps {
  to?: string;
  inverted?: boolean;
  showSubtitle?: boolean;
}

export function BrandLogo({ to = '/', inverted = false, showSubtitle = false }: BrandLogoProps) {
  const content = (
    <span className="inline-flex items-center gap-2.5">
      <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-brand-navy text-white shadow-sm ring-1 ring-white/10">
        <svg viewBox="0 0 28 28" className="h-5 w-5" fill="none" aria-hidden="true">
          <circle cx="14" cy="14" r="8" stroke="#2DD4BF" strokeWidth="2" />
          <circle cx="14" cy="14" r="3.2" fill="#38BDF8" />
          <path
            d="M14 2.5V6M14 22V25.5M2.5 14H6M22 14H25.5"
            stroke="#94A3B8"
            strokeWidth="1.6"
            strokeLinecap="round"
          />
        </svg>
      </span>
      <span className="flex flex-col leading-none">
        <span
          className={`text-base font-bold tracking-tight ${
            inverted ? 'text-white' : 'text-brand-navy'
          }`}
        >
          Retina<span className="text-brand-teal">AI</span>
        </span>
        {showSubtitle && (
          <span className={`mt-1 text-[11px] font-medium ${inverted ? 'text-slate-300' : 'text-ink-muted'}`}>
            Research Screening Suite
          </span>
        )}
      </span>
    </span>
  );

  return (
    <Link to={to} className="inline-flex items-center focus-visible:outline-none">
      {content}
    </Link>
  );
}
