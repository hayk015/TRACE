import type { Config } from "tailwindcss"

const config = {
  darkMode: ["class"],
  content: [
    './pages/**/*.{ts,tsx}',
    './components/**/*.{ts,tsx}',
    './app/**/*.{ts,tsx}',
    './src/**/*.{ts,tsx}',
  ],
  prefix: "",
  theme: {
    container: {
      center: true,
      padding: "var(--page-gutter)",
      screens: {
        "2xl": "1440px",
      },
    },
    extend: {
      spacing: {
        "space-1": "var(--space-1)",
        "space-2": "var(--space-2)",
        "space-3": "var(--space-3)",
        "space-4": "var(--space-4)",
        "space-5": "var(--space-5)",
        "space-6": "var(--space-6)",
        "space-8": "var(--space-8)",
        "space-10": "var(--space-10)",
        "space-12": "var(--space-12)",
        "space-16": "var(--space-16)",
        "space-20": "var(--space-20)",
        "space-24": "var(--space-24)",
        "space-32": "var(--space-32)",
      },
      fontSize: {
        display: [
          "var(--text-display)",
          {
            lineHeight: "var(--line-display)",
            letterSpacing: "var(--tracking-display)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
        h1: [
          "var(--text-h1)",
          {
            lineHeight: "var(--line-h1)",
            letterSpacing: "var(--tracking-h1)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
        h2: [
          "var(--text-h2)",
          {
            lineHeight: "var(--line-h2)",
            letterSpacing: "var(--tracking-h2)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
        h3: [
          "var(--text-h3)",
          {
            lineHeight: "var(--line-h3)",
            letterSpacing: "var(--tracking-h3)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
        h4: [
          "var(--text-h4)",
          {
            lineHeight: "var(--line-h4)",
            letterSpacing: "var(--tracking-heading)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
        h5: [
          "var(--text-h5)",
          {
            lineHeight: "var(--line-h5)",
            letterSpacing: "var(--tracking-body)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
        h6: [
          "var(--text-h6)",
          {
            lineHeight: "var(--line-h6)",
            letterSpacing: "var(--tracking-body)",
            fontWeight: "var(--weight-semibold)",
          },
        ],
      },
      colors: {
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        primary: {
          DEFAULT: "hsl(var(--primary))",
          foreground: "hsl(var(--primary-foreground))",
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary))",
          foreground: "hsl(var(--secondary-foreground))",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive))",
          foreground: "hsl(var(--destructive-foreground))",
        },
        muted: {
          DEFAULT: "hsl(var(--muted))",
          foreground: "hsl(var(--muted-foreground))",
        },
        accent: {
          DEFAULT: "hsl(var(--accent))",
          foreground: "hsl(var(--accent-foreground))",
        },
        popover: {
          DEFAULT: "hsl(var(--popover))",
          foreground: "hsl(var(--popover-foreground))",
        },
        card: {
          DEFAULT: "hsl(var(--card))",
          foreground: "hsl(var(--card-foreground))",
        },
      },
      borderRadius: {
        sm: "var(--radius-sm)",
        md: "var(--radius-md)",
        lg: "var(--radius-lg)",
        xl: "var(--radius-xl)",
        "2xl": "var(--radius-2xl)",
        modal: "var(--radius-modal)",
        full: "var(--radius-pill)",
      },
      keyframes: {
        "accordion-down": {
          from: { height: "0" },
          to: { height: "var(--radix-accordion-content-height)" },
        },
        "accordion-up": {
          from: { height: "var(--radix-accordion-content-height)" },
          to: { height: "0" },
        },
      },
      animation: {
        "accordion-down": "accordion-down 0.2s ease-out",
        "accordion-up": "accordion-up 0.2s ease-out",
      },
    },
  },
  plugins: [require("tailwindcss-animate")],
} satisfies Config

export default config
