import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import path from 'node:path';

const frontendRoot = '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend';
const modules = path.join(frontendRoot, 'node_modules');

export default defineConfig({
  root: frontendRoot,
  plugins: [react()],
  resolve: {
    dedupe: ['react', 'react-dom'],
    alias: {
      react: path.join(modules, 'react'),
      'react-dom': path.join(modules, 'react-dom'),
      '@testing-library/react': path.join(modules, '@testing-library/react/dist/index.js'),
      vitest: path.join(modules, 'vitest/dist/index.js'),
    },
  },
  test: {
    environment: 'jsdom',
    globals: false,
    include: ['/mnt/nvme1tb/repos/triple-hybrid-rag/.sisyphus/evidence/verification-resume-20260911/phase-b/tenant-context-race/TenantContext.pending-switch.test.tsx'],
  },
});
