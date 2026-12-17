import { CheckCircle2, Info } from 'lucide-react';
import { Card, CardHeader } from '@/components/common/Card';
import { MAX_UPLOAD_SIZE_LABEL } from '@/utils/fileValidation';

const REQUIREMENTS = [
  'Color retinal fundus photograph captured via standard mydriatic or non-mydriatic fundus camera.',
  'Centered field of view showing the optic disc, macula, and major retinal vascular arcades.',
  'Adequate focus and even illumination without severe motion blur, lens artifacts, or glare.',
  `Accepted file types: JPG, JPEG, or PNG up to ${MAX_UPLOAD_SIZE_LABEL}.`,
  'Remove any personally identifiable metadata or overlays before uploading for research screening.',
];

export function ImageRequirementsCard() {
  return (
    <Card>
      <CardHeader
        title="Acceptable Fundus Image Requirements"
        subtitle="Guidance for reliable research screening inference"
      />
      <ul className="mt-4 space-y-3">
        {REQUIREMENTS.map((req) => (
          <li key={req} className="flex items-start gap-2.5 text-xs leading-relaxed text-ink-secondary">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-brand-teal" aria-hidden="true" />
            <span>{req}</span>
          </li>
        ))}
      </ul>

      <div className="mt-5 flex items-start gap-2.5 rounded-control border border-slate-200 bg-surface-subtle p-3 text-xs text-ink-muted">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-brand-blue" aria-hidden="true" />
        <span>
          Uploaded images remain in volatile browser memory during preview and are never persisted to browser storage.
        </span>
      </div>
    </Card>
  );
}
