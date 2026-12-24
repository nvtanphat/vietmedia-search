import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: {
          50: "#FFFFFF",
          100: "#FAFAFA",
          200: "#F4F4F5",
          300: "#E4E4E7",
        },
        ink: {
          950: "#09090B",
          900: "#18181B",
          700: "#3F3F46",
          500: "#71717A",
          300: "#A1A1AA",
          200: "#E4E4E7",
          100: "#F4F4F5",
        },
        brand: {
          700: "#18181B",
          600: "#27272A",
          500: "#3F3F46",
          100: "#F4F4F5",
          50: "#FAFAFA",
        },
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
