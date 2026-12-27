/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ["Manrope", "ui-sans-serif", "system-ui", "sans-serif"] },
      colors: { ink: { 950: "#0b0d17", 900: "#10131f", 800: "#171b2b" } },
      keyframes: {
        shimmer: { "0%": { backgroundPosition: "-400px 0" }, "100%": { backgroundPosition: "400px 0" } },
        wave: { "0%,60%,100%": { transform: "translateY(0)" }, "30%": { transform: "translateY(-6px)" } },
        glow: { "0%,100%": { boxShadow: "0 0 0 0 rgba(129,140,248,.35)" }, "50%": { boxShadow: "0 0 22px 2px rgba(129,140,248,.45)" } },
      },
      animation: {
        shimmer: "shimmer 1.6s linear infinite",
        wave: "wave 1.1s ease-in-out infinite",
        glow: "glow 2s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
