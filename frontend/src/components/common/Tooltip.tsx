import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { HelpCircle } from 'lucide-react';

interface TooltipProps {
  content: string;
  label: string;
  children?: ReactNode;
  align?: 'center' | 'left' | 'right';
  className?: string;
}

/**
 * Lightweight, accessible tooltip supporting hover, keyboard focus, Escape dismissal,
 * and tap/click toggle on touch devices without requiring external dependencies.
 */
export function Tooltip({
  content,
  label,
  children,
  align = 'center',
  className = '',
}: TooltipProps) {
  const [hoverOpen, setHoverOpen] = useState(false);
  const [focusOpen, setFocusOpen] = useState(false);
  const [clickOpen, setClickOpen] = useState(false);
  const pointerDownRef = useRef(false);
  const tooltipId = useId();
  const wrapperRef = useRef<HTMLSpanElement | null>(null);

  const open = hoverOpen || focusOpen || clickOpen;

  useEffect(() => {
    if (!open) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setHoverOpen(false);
        setFocusOpen(false);
        setClickOpen(false);
      }
    };

    const handleOutsidePointer = (e: PointerEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setHoverOpen(false);
        setFocusOpen(false);
        setClickOpen(false);
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handleOutsidePointer);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handleOutsidePointer);
    };
  }, [open]);

  const positionClasses =
    align === 'left'
      ? 'left-0'
      : align === 'right'
        ? 'right-0'
        : 'left-1/2 -translate-x-1/2';

  return (
    <span
      ref={wrapperRef}
      onMouseEnter={() => setHoverOpen(true)}
      onMouseLeave={() => setHoverOpen(false)}
      className={`relative inline-flex items-center ${className}`}
    >
      <button
        type="button"
        aria-label={label}
        aria-describedby={open ? tooltipId : undefined}
        aria-expanded={open}
        onPointerDown={() => {
          pointerDownRef.current = true;
        }}
        onFocus={() => {
          if (pointerDownRef.current) {
            pointerDownRef.current = false;
            return;
          }
          setFocusOpen(true);
        }}
        onBlur={() => {
          setFocusOpen(false);
          setClickOpen(false);
        }}
        onClick={(e) => {
          e.stopPropagation();
          pointerDownRef.current = false;
          if (clickOpen) {
            setClickOpen(false);
            setHoverOpen(false);
            setFocusOpen(false);
          } else {
            setClickOpen(true);
          }
        }}
        className="inline-flex items-center justify-center rounded-full text-ink-muted transition-colors duration-150 hover:text-brand-blue focus-visible:text-brand-blue"
      >
        {children ?? <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />}
      </button>

      {open && (
        <span
          id={tooltipId}
          role="tooltip"
          className={`pointer-events-none absolute bottom-full z-50 mb-2 w-64 rounded-control border border-slate-700 bg-brand-navy px-3 py-2 text-left text-[11px] font-normal normal-case tracking-normal leading-relaxed text-slate-100 shadow-elevated transition-opacity duration-150 ${positionClasses}`}
        >
          {content}
        </span>
      )}
    </span>
  );
}
