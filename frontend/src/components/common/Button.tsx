import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Loader2 } from 'lucide-react';

type ButtonVariant = 'primary' | 'secondary' | 'outline' | 'ghost' | 'danger';
type ButtonSize = 'sm' | 'md' | 'lg';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  loading?: boolean;
  iconLeft?: ReactNode;
  iconRight?: ReactNode;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    'retina-button bg-brand-navy text-white hover:bg-brand-navy-dark border border-transparent',
  secondary:
    'retina-button bg-brand-blue text-white hover:bg-sky-700 border border-transparent',
  outline:
    'bg-white text-ink-primary border border-surface-border hover:border-brand-blue/40 hover:bg-sky-50/45 hover:text-brand-navy',
  ghost:
    'bg-transparent text-ink-secondary hover:bg-sky-50/70 hover:text-brand-navy border border-transparent',
  danger:
    'retina-button bg-red-600 text-white hover:bg-red-700 border border-transparent',
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: 'h-8 px-3 text-xs gap-1.5',
  md: 'h-10 px-4 text-sm gap-2',
  lg: 'h-11 px-5 text-sm gap-2',
};

export function Button({
  variant = 'primary',
  size = 'md',
  loading = false,
  disabled,
  iconLeft,
  iconRight,
  className = '',
  children,
  type = 'button',
  ...rest
}: ButtonProps) {
  return (
    <button
      type={type}
      disabled={disabled || loading}
      className={`inline-flex items-center justify-center rounded-control font-medium transition-[background-color,border-color,color,transform,box-shadow] duration-150 ease-out enabled:hover:scale-[1.02] enabled:active:scale-[0.985] disabled:cursor-not-allowed disabled:opacity-55 disabled:transform-none disabled:transition-none motion-reduce:transition-none motion-reduce:enabled:hover:scale-100 motion-reduce:enabled:active:scale-100 ${VARIANT_CLASSES[variant]} ${SIZE_CLASSES[size]} ${className}`}
      {...rest}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin shrink-0" aria-hidden="true" /> : iconLeft}
      <span>{children}</span>
      {!loading && iconRight}
    </button>
  );
}
