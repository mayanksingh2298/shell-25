import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    allowedHosts: ['bobtheblender.fit', 'localhost', '127.0.0.1'],
    proxy: {
      '/health': 'http://localhost:8000',
      '/models': 'http://localhost:8000',
      '/predict': 'http://localhost:8000',
      '/inference': 'http://localhost:8000',
      '/train': 'http://localhost:8000',
      '/explain': 'http://localhost:8000',
      '/report': 'http://localhost:8000',
      '/copilot': 'http://localhost:8000',
    },
  },
})

