import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: {
          50: "#FCFCFB",
          100: "#F6F7F4",
          200: "#ECEEE9",
          300: "#E2E5DF",
        },
        ink: {
          950: "#161B19",
          900: "#1F2623",
          700: "#434C47",
          500: "#6B7570",
          300: "#9AA39E",
          200: "#D5DBD7",
          100: "#EEF1EE",
        },
        brand: {
          700: "#0B5844",
          600: "#0F6F56",
          500: "#138063",
          100: "#E2F0EB",
          50: "#F1F8F5",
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
