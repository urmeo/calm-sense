export const dashboardRoutes = [
  { path: '/', label: 'Dashboard' },
  { path: '/signals', label: 'Signal Explorer' },
  { path: '/explain', label: 'Explainability' },
  { path: '/models', label: 'Model Comparison' },
  { path: '/calibration', label: 'Calibration' },
  { path: '/about', label: 'About' },
] as const;

export type DashboardRoute = (typeof dashboardRoutes)[number];
