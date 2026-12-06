/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      // One palette for the landing page and Studio. `slate` is the warm paper-to-ink neutral scale and `blue` the
      // muted slate-blue used for links, info states and focus, so existing utility classes pick the theme up.
      // Every text/background pair in use keeps WCAG AA contrast (600+ on white or paper; 100-200 on 900).
      colors: {
        slate: {
          50: "#f5f1e8", 100: "#ebe5d6", 200: "#d8d0bd", 300: "#c2b9a3", 400: "#8f8775", 500: "#736c5c",
          600: "#5c5648", 700: "#453f33", 800: "#2c2820", 900: "#17150f", 950: "#0d0c08",
        },
        blue: {
          50: "#eef3f5", 100: "#dbe5ea", 200: "#b9cbd4", 300: "#8fa9b6", 400: "#668696", 500: "#4d6b7a",
          600: "#415b69", 700: "#354c58", 800: "#2b3d47", 900: "#22313a", 950: "#151f25",
        },
        paper: "#f5f1e8",
        card: "#fbf9f3",
        sand: "#dcb877",
        ochre: "#c28424",
        clay: { DEFAULT: "#b04a2a", dark: "#8f3a1f" },
      },
      fontFamily: {
        // System fonts only: nothing is fetched from a CDN.
        sans: ["system-ui", "-apple-system", "Segoe UI", "Roboto", "Noto Sans", "Helvetica Neue", "Arial", "sans-serif"],
        serif: ["ui-serif", "New York", "Iowan Old Style", "Palatino Linotype", "Palatino", "Georgia", "serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "Liberation Mono", "monospace"],
      },
    },
  },
  plugins: [],
};
