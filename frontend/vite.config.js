import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/health': 'http://127.0.0.1:8000',
      '/predict': 'http://127.0.0.1:8000',
      '/model-info': 'http://127.0.0.1:8000',
      '/tolls': 'http://127.0.0.1:8000',
      '/history': 'http://127.0.0.1:8000',
      '/monitoring': 'http://127.0.0.1:8000',
    },
  },
})
