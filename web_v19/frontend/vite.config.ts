import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const allowedHosts = ["gpu-t4-s-ass1c0-2v95o5tr4k32f.asia-southeast1-c.c.codatalab-user-runtimes.internal", "5173-gpu-t4-s-ass1c0-2v95o5tr4k32f-c.asia-southeast1.prod.r.colab.dev"];

const proxy = {
  
    
    '/reports': {
      target: 'http://127.0.0.1:' + (process.env.CV_REPORT_PORT || '8002'),
      changeOrigin: true
    },
    '/analytics':
     {
      target: 'http://127.0.0.1:' + (process.env.CV_PITCH_PORT || '8001'),
      changeOrigin: true
    },
    '/api':
     {
    target: 'http://127.0.0.1:' + (process.env.CV_API_PORT || '8000'),
    changeOrigin: true
  }
};

export default defineConfig({
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {

          const path = id.replace(/\\/g, '/');

          if (!path.includes('/node_modules/')) {
            return;
          }

          if (
            /\/node_modules\/(react|react-dom|scheduler)\//.test(path)
          ) {
            return 'react-vendor';
          }

          if (
            /\/node_modules\/(recharts|d3-[^/]+|victory-vendor)\//.test(path)
          ) {
            return 'chart-vendor';
          }
        }
      }
    }
  },

  plugins: [react()],

  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    allowedHosts,
    proxy
  },

  preview: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    allowedHosts,
    proxy
  }
});
