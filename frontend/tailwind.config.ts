import type { Config } from 'tailwindcss'

const pair = (name: string) => ({ DEFAULT: `var(--${name})`, foreground: `var(--${name}-foreground)` })
const severity = (name: string) => ({ DEFAULT: `var(--${name})`, surface: `var(--${name}-surface)` })

const config: Config = {
  content: ['./src/**/*.{js,ts,jsx,tsx,mdx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['var(--font-sans)'],
        display: ['var(--font-display)'],
        mono: ['var(--font-mono)'],
      },
      colors: {
        border: { DEFAULT: 'var(--border)', strong: 'var(--border-strong)' },
        input: 'var(--input)',
        ring: 'var(--ring)',
        background: 'var(--background)',
        foreground: 'var(--foreground)',
        porcelain: 'var(--porcelain)',
        linen: 'var(--linen)',
        stone: 'var(--stone)',
        sand: 'var(--sand)',
        control: 'var(--border-control)',
        paper: 'var(--paper)',
        ink: { DEFAULT: 'var(--ink)', soft: 'var(--ink-soft)' },
        link: 'var(--link)',
        primary: pair('primary'),
        secondary: pair('secondary'),
        destructive: pair('destructive'),
        muted: pair('muted'),
        accent: pair('accent'),
        popover: pair('popover'),
        card: pair('card'),
        critical: severity('critical'),
        high: severity('high'),
        medium: severity('medium'),
        low: severity('low'),
      },
    },
  },
  plugins: [],
}

export default config
