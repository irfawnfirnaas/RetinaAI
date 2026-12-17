import { useRef, useState, type ChangeEvent } from 'react';
import { CheckCircle2, ImageIcon, RefreshCw, Trash2 } from 'lucide-react';
import { formatFileSize } from '@/utils/fileValidation';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { Card } from '@/components/common/Card';

interface ImagePreviewCardProps {
  file: File;
  previewUrl: string;
  disabled?: boolean;
  onReplace: (file: File) => void;
  onRemove: () => void;
}

export function ImagePreviewCard({
  file,
  previewUrl,
  disabled = false,
  onReplace,
  onRemove,
}: ImagePreviewCardProps) {
  const replaceInputRef = useRef<HTMLInputElement | null>(null);
  const [dimensions, setDimensions] = useState<{ width: number; height: number } | null>(null);

  const handleReplaceChange = (e: ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    if (selected) onReplace(selected);
    e.target.value = '';
  };

  return (
    <Card interactive padding="md" className="border-emerald-200/80">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-surface-border pb-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-emerald-50 text-emerald-700">
            <ImageIcon className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <p className="truncate text-sm font-semibold text-ink-primary">{file.name}</p>
              <Badge tone="success">
                <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                <span>Ready for Screening</span>
              </Badge>
            </div>
            <p className="text-xs text-ink-muted tabular-nums">
              {formatFileSize(file.size)}
              {dimensions ? ` · ${dimensions.width} × ${dimensions.height} px` : ''}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={replaceInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={handleReplaceChange}
            className="sr-only"
            aria-label="Replace retinal fundus image"
          />
          <Button
            variant="outline"
            size="sm"
            disabled={disabled}
            onClick={() => replaceInputRef.current?.click()}
            iconLeft={<RefreshCw className="h-3.5 w-3.5" />}
          >
            Replace
          </Button>
          <Button
            variant="ghost"
            size="sm"
            disabled={disabled}
            onClick={onRemove}
            iconLeft={<Trash2 className="h-3.5 w-3.5 text-red-600" />}
            className="text-red-600 hover:bg-red-50 hover:text-red-700"
          >
            Remove
          </Button>
        </div>
      </div>

      <div className="mt-4 flex justify-center rounded-control bg-slate-950 p-3">
        <img
          src={previewUrl}
          alt={`Preview of selected retinal fundus image ${file.name}`}
          onLoad={(e) => {
            const img = e.currentTarget;
            setDimensions({ width: img.naturalWidth, height: img.naturalHeight });
          }}
          className="max-h-80 w-auto rounded object-contain"
        />
      </div>
    </Card>
  );
}
