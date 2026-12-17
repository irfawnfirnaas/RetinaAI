import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        brand: {
          navy: 'var(--color-primary)',
          'navy-dark': 'var(--color-primary-hover)',
          blue: 'var(--color-secondary)',
          teal: 'var(--color-accent)',
          'teal-soft': 'var(--color-accent-soft)',
        },
        surface: {
          bg: 'var(--color-bg)',
          card: 'var(--color-surface)',
          subtle: 'var(--color-surface-subtle)',
          border: 'var(--color-border)',
        },
        ink: {
          primary: 'var(--color-text-primary)',
          secondary: 'var(--color-text-secondary)',
          muted: 'var(--color-text-muted)',
        },
        lesion: {
          microaneurysm: 'var(--color-lesion-ma)',
          hemorrhage: 'var(--color-lesion-he)',
          hardExudate: 'var(--color-lesion-ex)',
          softExudate: 'var(--color-lesion-se)',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      boxShadow: {
        card: 'var(--shadow-card)',
        elevated: 'var(--shadow-elevated)',
      },
      borderRadius: {
        card: 'var(--radius-card)',
        control: 'var(--radius-control)',
      },
    },
  },
  plugins: [],
} satisfies Config;
