import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(
  new URL('../src/pages/leads/LeadsQueue.tsx', import.meta.url),
  'utf8'
);

test('LeadsQueue requests server pages with limit and offset', () => {
  assert.match(source, /const PAGE_SIZE = 100/);
  assert.match(source, /const \[page, setPage\] = useState\(0\)/);
  assert.match(source, /const offset = page \* PAGE_SIZE/);
  assert.match(source, /useLeads\(\{\s*limit: PAGE_SIZE,\s*offset,/);
  assert.match(source, /const totalLeads = pageData\?\.total \?\? leads\.length/);
  assert.match(source, /const serverLimit = pageData\?\.limit \?\? PAGE_SIZE/);
  assert.match(source, /const serverOffset = pageData\?\.offset \?\? offset/);
  assert.match(source, /disabled=\{!canGoPrevious\}/);
  assert.match(source, /disabled=\{!canGoNext\}/);
});

test('LeadsQueue resets pagination and selection when tenant changes', () => {
  assert.match(source, /const establishmentId = useEstablishmentId\(\)/);
  assert.match(source, /useEffect\(\(\) => \{\s*setPage\(0\);\s*setSelectedLeadId\(null\);\s*\}, \[establishmentId\]\)/);
});

test('LeadsQueue derives selected lead details from current page data', () => {
  assert.match(source, /const \[selectedLeadId, setSelectedLeadId\] = useState<string \| null>\(null\)/);
  assert.match(source, /leads\.find\(\(lead\) => lead\.id === selectedLeadId\) \?\? null/);
  assert.match(source, /onClick=\{\(\) => setSelectedLeadId\(lead\.id\)\}/);
  assert.match(source, /border: selectedLeadId === lead\.id/);
  assert.doesNotMatch(source, /useState<Lead \| null>\(null\)/);
  assert.doesNotMatch(source, /setSelectedLead\(lead\)/);
});

test('LeadsQueue labels search as current-page filtering only', () => {
  assert.match(source, /placeholder="Search current page\.\.\."/);
  assert.match(source, /aria-label="Search current page leads"/);
  assert.match(source, /Search filters current page only\./);
});
