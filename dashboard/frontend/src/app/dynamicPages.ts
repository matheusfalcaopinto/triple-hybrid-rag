import type { ComponentType } from 'react';
import HTMXDashboard from '../components/HTMXDashboard';
import OntologyReview from '../components/OntologyReview';

export interface DynamicPage {
  id: string;
  label: string;
  icon?: string;
  component: ComponentType<Record<string, never>>;
}

export const dynamicPages = new Map<string, DynamicPage>();

// Register known dynamic pages
dynamicPages.set('htmx', {
  id: 'htmx',
  label: 'HTMX Dashboard',
  icon: 'code',
  component: HTMXDashboard,
});

dynamicPages.set('ontology-review', {
  id: 'ontology-review',
  label: 'Ontology Review',
  icon: 'share-2',
  component: OntologyReview,
});
