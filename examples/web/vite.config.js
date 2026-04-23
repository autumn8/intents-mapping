import { defineConfig } from 'vite';

export default defineConfig({
  server: { port: 5173, open: true },
  // Transformers.js ships WASM files and dynamic imports; exclude from prebundling.
  optimizeDeps: { exclude: ['@huggingface/transformers'] },
});
