export default {
  root: '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend',
  resolve: {
    alias: {
      react: '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/node_modules/react',
      'react/jsx-dev-runtime': '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/node_modules/react/jsx-dev-runtime.js',
      'react/jsx-runtime': '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/node_modules/react/jsx-runtime.js',
      'react-dom': '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/node_modules/react-dom',
    },
  },
  esbuild: {
    jsx: 'automatic',
  },
  test: {
    environment: 'jsdom',
    globals: false,
    include: ['/mnt/nvme1tb/repos/triple-hybrid-rag/.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/AuthContext.login-reject-after-pending-refresh.test.tsx'],
    exclude: [],
  },
};
