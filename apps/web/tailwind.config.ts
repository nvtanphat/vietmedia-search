import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "#0B0E11",
          900: "#11161C",
          800: "#1A212B",
          700: "#26303D",
          500: "#5D6B7E",
          300: "#A8B3C2",
          100: "#E8EDF3",
        },
        signal: {
          500: "#0EA5A4",
          400: "#2DD4BF",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
