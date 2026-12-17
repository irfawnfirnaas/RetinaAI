import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { UploadCloud } from 'lucide-react';
import { MAX_UPLOAD_SIZE_LABEL } from '@/utils/fileValidation';

interface FundusDropzoneProps {
  onFileSelected: (file: File) => void;
  disabled?: boolean;
  hasError?: boolean;
}

export function FundusDropzone({
  onFileSelected,
  disabled = false,
  hasError = false,
}: FundusDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!disabled) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      onFileSelected(dropped);
    }
  };

  const handleChange = (e: ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    if (selected) {
      onFileSelected(selected);
    }
    // Reset value so choosing the same file after removal still triggers onChange
    e.target.value = '';
  };

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`group relative flex flex-col items-center justify-center rounded-card border-2 border-dashed px-6 py-12 text-center transition-[border-color,background-color,box-shadow] duration-200 ease-out motion-reduce:transition-none ${
        disabled
          ? 'cursor-not-allowed border-slate-200 bg-slate-50 opacity-60'
          : isDragging
            ? 'border-brand-blue bg-sky-50/85 shadow-elevated ring-2 ring-brand-blue/25'
            : hasError
              ? 'border-red-400 bg-red-50/55 hover:border-red-500'
              : 'border-slate-300 bg-surface-subtle hover:border-brand-blue hover:bg-sky-50/45'
      }`}
    >
      <input
        ref={inputRef}
        id="fundus-file-input"
        type="file"
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        onChange={handleChange}
        disabled={disabled}
        className="sr-only"
        aria-label="Upload retinal fundus image"
      />

      <div
        className={`flex h-12 w-12 items-center justify-center rounded-full transition-colors duration-200 ease-out ${
          disabled
            ? 'bg-slate-200 text-slate-400'
            : isDragging
              ? 'bg-brand-blue/15 text-brand-blue'
              : hasError
                ? 'bg-red-100 text-red-700'
                : 'bg-brand-navy/10 text-brand-navy group-hover:bg-brand-blue/15 group-hover:text-brand-blue'
        }`}
      >
        <UploadCloud className="h-6 w-6" aria-hidden="true" />
      </div>

      <p className="mt-4 text-sm font-semibold text-ink-primary">
        {isDragging
          ? 'Release to select retinal fundus image'
          : 'Drag and drop a retinal fundus image here'}
      </p>
      <p className="mt-1 text-xs text-ink-muted">
        Supported formats: JPG, JPEG, PNG · Maximum size: {MAX_UPLOAD_SIZE_LABEL}
      </p>

      <label
        htmlFor="fundus-file-input"
        className={`mt-5 inline-flex cursor-pointer items-center rounded-control border border-surface-border bg-white px-4 py-2 text-sm font-medium text-brand-navy shadow-sm transition-[background-color,border-color,transform] duration-150 ease-out hover:border-brand-blue/50 hover:bg-sky-50/50 active:scale-[0.985] ${
          disabled ? 'pointer-events-none opacity-50' : ''
        }`}
      >
        Browse Files
      </label>
    </div>
  );
}
