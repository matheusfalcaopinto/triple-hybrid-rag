import assert from 'node:assert/strict';
import { readFile, readdir, stat } from 'node:fs/promises';
import { join, relative } from 'node:path';
import test from 'node:test';

const projectRoot = new URL('..', import.meta.url).pathname;
const dockerfilePath = join(projectRoot, 'Dockerfile');
const dockerignorePath = join(projectRoot, '.dockerignore');

test('Docker build recipe uses an explicit Vite input allowlist', async () => {
  const dockerfile = await readFile(dockerfilePath, 'utf8');
  const copyInstructions = parseCopyInstructions(dockerfile);

  assert.equal(
    copyInstructions.some((instruction) => instruction.sources.length === 1 && instruction.sources[0] === '.'),
    false,
    'Dockerfile must not use COPY . . because local .env and tooling files can affect builds'
  );
  assert.deepEqual(
    copyInstructions.filter((instruction) => instruction.stage === 'build').map((instruction) => instruction.sources),
    [
      ['package.json', 'package-lock.json'],
      ['index.html'],
      ['vite.config.ts'],
      ['tsconfig.json'],
      ['public'],
      ['src'],
    ],
    'Docker build stage should copy only the package lockfile and Vite app inputs'
  );
  assert.deepEqual(
    copyInstructions.filter((instruction) => instruction.destination === '/etc/nginx/conf.d/default.conf').map((instruction) => instruction.sources),
    [['nginx.conf']],
    'nginx.conf should be copied only into the runtime image'
  );
});

test('Docker ignore excludes credentials, local tooling, and generated outputs at any depth', async () => {
  const dockerignore = await readFile(dockerignorePath, 'utf8');
  const ignored = new Set(
    dockerignore
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line && !line.startsWith('#'))
  );

  for (const pattern of [
    '.env',
    '.env.*',
    '**/.env',
    '**/.env.*',
    'node_modules',
    '**/node_modules',
    'dist',
    '**/dist',
    '.git',
    '**/.git',
    '.omx',
    '**/.omx',
    '.sisyphus',
    '**/.sisyphus',
    '*.log',
    '**/*.log',
  ]) {
    assert.ok(ignored.has(pattern), `.dockerignore missing ${pattern}`);
  }
});

test('explicit build inputs cover current Vite source and public assets only', async () => {
  const dockerfile = await readFile(dockerfilePath, 'utf8');
  const copiedBuildInputs = new Set(
    parseCopyInstructions(dockerfile)
      .filter((instruction) => instruction.stage === 'build')
      .flatMap((instruction) => instruction.sources)
  );
  const expectedBuildInputs = new Set([
    'package.json',
    'package-lock.json',
    'index.html',
    'vite.config.ts',
    'tsconfig.json',
    'public',
    'src',
  ]);
  assert.deepEqual(copiedBuildInputs, expectedBuildInputs);

  const requiredPaths = await listRequiredBuildPaths();
  for (const path of requiredPaths) {
    assert.ok(
      isCoveredByBuildInput(path, copiedBuildInputs),
      `${path} is required by the Vite app but is not covered by an explicit Docker COPY input`
    );
  }

  for (const excluded of ['.env', '.env.local', '.env.production', 'tests', 'dist', 'node_modules', '.omx']) {
    assert.equal(
      isCoveredByBuildInput(excluded, copiedBuildInputs),
      false,
      `${excluded} must not be copied into the Docker build context by the build stage`
    );
  }
});

function parseCopyInstructions(dockerfile) {
  let currentStage = null;
  const instructions = [];
  for (const line of dockerfile.split(/\r?\n/).map((entry) => entry.trim())) {
    const fromMatch = line.match(/^FROM\s+\S+(?:\s+AS\s+(\S+))?/i);
    if (fromMatch) {
      currentStage = fromMatch[1] ?? null;
      continue;
    }
    if (line.startsWith('COPY ')) {
      const withoutCopy = line.slice('COPY '.length).trim();
      const tokens = withoutCopy.split(/\s+/);
      const fromIndex = tokens.findIndex((token) => token.startsWith('--from='));
      const relevantTokens = fromIndex === 0 ? tokens.slice(1) : tokens;
      assert.ok(relevantTokens.length >= 2, `Malformed COPY instruction: ${line}`);
      instructions.push({
        raw: line,
        stage: currentStage,
        from: fromIndex === 0 ? tokens[fromIndex].slice('--from='.length) : null,
        sources: relevantTokens.slice(0, -1),
        destination: relevantTokens.at(-1),
      });
    }
  }
  return instructions;
}

async function listRequiredBuildPaths() {
  const paths = ['package.json', 'package-lock.json', 'index.html', 'vite.config.ts', 'tsconfig.json'];
  for (const directory of ['src', 'public']) {
    for (const file of await walk(join(projectRoot, directory))) {
      paths.push(relative(projectRoot, file));
    }
  }
  return paths;
}

async function walk(directory) {
  const entries = await readdir(directory);
  const files = [];
  for (const entry of entries) {
    const path = join(directory, entry);
    const info = await stat(path);
    if (info.isDirectory()) {
      files.push(...await walk(path));
    } else {
      files.push(path);
    }
  }
  return files;
}

function isCoveredByBuildInput(path, copiedBuildInputs) {
  return copiedBuildInputs.has(path) || [...copiedBuildInputs].some((input) => path.startsWith(`${input}/`));
}
