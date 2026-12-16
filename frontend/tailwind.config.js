/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        stair: {
          bg: '#080B16',
          sidebar: '#0D1222',
          card: '#11182B',
          elevated: '#161F38',
          primary: '#8B5CF6',
          secondary: '#3B82F6',
          accent: '#22D3EE',
          text: '#F8FAFC',
          muted: '#94A3B8',
        },
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['"Fira Code"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        'glow-primary': '0 0 28px -6px rgba(139, 92, 246, 0.35)',
        'glow-secondary': '0 0 28px -6px rgba(59, 130, 246, 0.3)',
        'glow-accent': '0 0 24px -6px rgba(34, 211, 238, 0.3)',
        'card-subtle': '0 10px 35px -12px rgba(2, 6, 23, 0.7)',
      },
      keyframes: {
        pulseGlow: {
          '0%, 100%': { opacity: '0.55' },
          '50%': { opacity: '1' },
        },
        shimmer: {
          '0%': { transform: 'translateX(-100%)' },
          '100%': { transform: 'translateX(100%)' },
        },
        pageEnter: {
          '0%': { opacity: '0', transform: 'translateY(8px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
      animation: {
        'pulse-glow': 'pulseGlow 3s ease-in-out infinite',
        shimmer: 'shimmer 1.8s infinite',
        'page-enter': 'pageEnter 260ms cubic-bezier(0.22, 1, 0.36, 1) forwards',
      },
    },
  },
  plugins: [],
}
