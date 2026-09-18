import { defineConfig } from 'vitest/config';
import react from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/node_modules/@vitejs/plugin-react/dist/index.js';

export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    globals: false,
    include: ['/mnt/nvme1tb/repos/triple-hybrid-rag/.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/AuthContext.login-reject-after-pending-refresh.test.tsx'],
    exclude: [],
  },
});
