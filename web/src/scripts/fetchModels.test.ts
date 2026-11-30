/**
 * Guards the catalog-driven CLI (`scripts/fetch_models.mjs`).
 *
 * The script parses `web/src/studio/modelCatalog.ts` at runtime, so this test
 * makes sure that contract never silently breaks: it must list the same jobs as
 * the TypeScript catalog, expose every documented flag, and fail loudly on an
 * unknown id.
 */
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { describe, expect, it } from 'vitest';
import { FETCH_JOBS } from '../studio/modelCatalog';

const run = promisify(execFile);
const repoRoot = join(__dirname, '..', '..', '..');
const scriptPath = join(repoRoot, 'scripts', 'fetch_models.mjs');

const execScript = (...args: string[]) =>
  run(process.execPath, [scriptPath, ...args], { cwd: repoRoot, timeout: 120_000 });

describe('scripts/fetch_models.mjs', () => {
  it('lists every catalog job from --list --json', async () => {
    const { stdout } = await execScript('--list', '--json');
    const parsed = JSON.parse(stdout) as {
      jobs: Array<{ id: string; kind: string; name: string }>;
      summary: { total: number };
    };

    expect(parsed.jobs).toHaveLength(FETCH_JOBS.length);
    expect(parsed.jobs.map((job) => job.id)).toEqual(FETCH_JOBS.map((job) => job.id));
    expect(parsed.summary.total).toBe(FETCH_JOBS.length);
  });

  it('documents every CLI flag in --help', async () => {
    const { stdout } = await execScript('--help');
    for (const flag of [
      '--list',
      '--id',
      '--kind',
      '--target',
      '--category',
      '--hololive-class',
      '--search',
      '--out',
      '--check',
      '--json',
    ]) {
      expect(stdout).toContain(flag);
    }
    expect(stdout).toContain('models/');
  });

  it('fails with a clear message for an unknown id', async () => {
    await expect(execScript('--id', 'not-a-real-model')).rejects.toThrow(/not-a-real-model/i);
  });

  it('never hard-codes model URLs outside the catalog', async () => {
    const source = await readFile(scriptPath, 'utf8');
    // Downstream hosts may only appear in the GitHub-API fallback probe.
    const hosts = new Set(source.match(/https:\/\/[a-z0-9.-]+/gi) ?? []);
    for (const host of hosts) {
      expect(['https://api.github.com', 'https://huggingface.co']).toContain(host.toLowerCase());
    }
  });
});
