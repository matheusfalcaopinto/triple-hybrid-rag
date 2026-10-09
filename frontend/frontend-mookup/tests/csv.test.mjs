import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

const source = await readFile(new URL('../src/utils/csv.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 },
}).outputText;
const { parseCsv, serializeCsv } = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`
);

test('CSV preserves commas, doubled quotes, CRLF, and multiline fields', () => {
  const rows = [
    ['phone', 'name', 'notes'],
    ['+15550000001', 'Silva, Ana', 'Said "hello"\r\nCall tomorrow'],
    ['+15550000002', '  preserve spaces  ', ''],
  ];
  assert.deepEqual(parseCsv(serializeCsv(rows)), rows);
  assert.deepEqual(parseCsv('\ufeffphone,name\r\n+15550000001,"Ana, Silva"\r\n'), [
    ['phone', 'name'], ['+15550000001', 'Ana, Silva'],
  ]);
});

test('CSV handles trailing empty fields and ignores empty physical records', () => {
  assert.deepEqual(parseCsv('\nphone,name,notes\n+1,,\n\n'), [
    ['phone', 'name', 'notes'], ['+1', '', ''],
  ]);
  assert.deepEqual(parseCsv(''), []);
});

test('Malformed quotes fail explicitly instead of silently corrupting a row', () => {
  for (const text of ['name\n"unterminated', 'name\nnot"quoted', 'name\n"closed"suffix']) {
    assert.throws(() => parseCsv(text), /CSV/);
  }
});
