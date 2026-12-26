import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        primary: "#171717",
        "on-primary": "#FFFFFF",
        secondary: "#5E5C56",
        "on-secondary": "#FFFFFF",
        "selection-accent": "#D7F34D",
        "on-selection-accent": "#171717",
        background: "#F6F4EE",
        "on-background": "#171717",
        surface: "#F6F4EE",
        "on-surface": "#171717",
        "surface-container-lowest": "#FFFFFF",
        "surface-container-low": "#EFECE4",
        "surface-container": "#FBF9F5",
        "surface-container-high": "#E8E4DA",
        "on-surface-variant": "#5E5C56",
        outline: "#75726B",
        "outline-variant": "#DCD8CE",
        sidebar: "#111111",
        "on-sidebar": "#FFFFFF",
        "sidebar-muted": "#9E9C95",
        error: "#BA1A1A",
        "on-error": "#FFFFFF",
        canvas: {
          50: "#F6F4EE",
          100: "#FBF9F5",
          200: "#EFECE4",
          300: "#DCD8CE",
        },
        ink: {
          950: "#171717",
          900: "#171717",
          800: "#2B2A27",
          700: "#3E3D39",
          500: "#5E5C56",
          300: "#9E9C95",
          200: "#DCD8CE",
          100: "#EFECE4",
        },
        brand: {
          700: "#171717",
          600: "#171717",
          500: "#3E3D39",
          100: "#D7F34D",
          50: "#FBF9F5",
        },
      },
      borderRadius: {
        sm: "6px",
        DEFAULT: "8px",
        md: "10px",
        lg: "12px",
        full: "9999px",
      },
      fontFamily: {
        display: ["var(--font-playfair)", "Georgia", "serif"],
        headline: ["var(--font-playfair)", "Georgia", "serif"],
        title: ["var(--font-sans)", "system-ui", "sans-serif"],
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        body: ["var(--font-sans)", "system-ui", "sans-serif"],
        label: ["var(--font-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      transitionDuration: {
        "state-change": "120ms",
        "surface-enter": "200ms",
      },
    },
  },
  plugins: [],
};

export default config;
