/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#070C17',
          900: '#0A1120',
          800: '#111B30',
          700: '#16233D',
          600: '#263859',
        },
      },
    },
  },
  plugins: [],
};
