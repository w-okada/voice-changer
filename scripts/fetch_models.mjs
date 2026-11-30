#!/usr/bin/env node
/**
 * KageVox — fetch Models & Voice Models from the terminal.
 *
 * Reads the same catalog the Web Studio Model Hub uses
 * (`web/src/studio/modelCatalog.ts`) and downloads every matching model into
 * `models/` (git-ignored), verifying each file with a real HTTP request.
 *
 *   node scripts/fetch_models.mjs --list
 *   node scripts/fetch_models.mjs --kind voice --hololive-class
 *   node scripts/fetch_models.mjs --id GawrGura_RVC --id CeresFauna_RVC
 *   node scripts/fetch_models.mjs --kind avatar --out models/vrm
 *   node scripts/fetch_models.mjs --check           # probe only, no download
 *
 * Flags:
 *   --list                Print the catalog and exit
 *   --id <modelId>        Fetch one model (repeatable)
 *   --kind <avatar|voice|support>
 *   --target <browser|server>
 *   --category <hololive-class|anime-rvc|official-character|tts|support>
 *   --hololive-class      Only Hololive-class stream assets
 *   --search <text>       Free-text filter
 *   --out <dir>           Output directory (default: models)
 *   --check               Only HEAD/ranged-GET every URL (no downloads)
 *   --json                Machine-readable output
 */
import { createWriteStream } from 'node:fs';
import { mkdir, rm, stat } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CATALOG_PATH = join(ROOT, 'web/src/studio/modelCatalog.ts');

// ---------------------------------------------------------------------------
// Catalog reader — extracts the data arrays from modelCatalog.ts by brace
// matching, so the CLI never needs a TypeScript toolchain.
// ---------------------------------------------------------------------------

function extractBalanced(source, openIndex, openChar, closeChar) {
  let depth = 0;
  let inString = null;
  for (let i = openIndex; i < source.length; i += 1) {
    const ch = source[i];
    if (inString) {
      if (ch === '\\') {
        i += 1;
      } else if (ch === inString) {
        inString = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') {
      inString = ch;
      continue;
    }
    if (ch === openChar) depth += 1;
    if (ch === closeChar) {
      depth -= 1;
      if (depth === 0) return source.slice(openIndex, i + 1);
    }
  }
  throw new Error(`Unbalanced ${openChar}${closeChar} in catalog source`);
}

function extractArrayDecl(source, name) {
  const pattern = 'const ' + name + '(: [^=]+)? = ' + String.fromCharCode(92) + '[';
  const match = new RegExp(pattern, 'm').exec(source);
  if (!match) throw new Error(`Could not find ${name} in catalog source`);
  const openIndex = match.index + match[0].length - 1;
  return extractBalanced(source, openIndex, '[', ']');
}

function normalizeCatalogSource(source) {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:'"`\\])\/\/[^\n]*/g, '$1')
    .replace(/^import[^\n]*\n/gm, '')
    .replace(/^export type [\s\S]*?\n\n/gm, '')
    .replace(/^export interface [\s\S]*?\n}\n/gm, '')
    // Node 22 only parses JS, so strip TypeScript-only syntax that survives above.
    .replace(/\bexport\s+/g, '')
    .replace(/\b(const|let|var)\s+(\w+)\s*:\s*[^=\n]+=/g, '$1 $2 =')
    .replace(/\b(const|let|var)\s+(\w+)\s+[A-Za-z0-9_]+\[\]\s*=/g, '$1 $2 =')
    .replace(/: readonly /g, ' ')
    .replace(/ as const/g, '')
    .replace(/\bArray<([^>]+)>/g, 'Array<$1>');
}

async function loadCatalog() {
  const { readFile } = await import('node:fs/promises');
  const raw = await readFile(CATALOG_PATH, 'utf8');
  const source = normalizeCatalogSource(raw);

  // Evaluate every `const X = [...]` declaration in file order so spreads like
  // `[...VRM_AVATAR_JOBS, ...BROWSER_VOICE_JOBS]` resolve correctly.
  // Only consts declared at column 0 are treated as arrays (skips the [] inside
  // object literals such as `companions: [...]`).
  const hfc = /\bconst HFC\s*=\s*['"]([^'"]+)['"]/.exec(source);
  const env = hfc ? { HFC: hfc[1] } : {};
  const declRe = /^(?:const|export const)\s+([A-Za-z0-9_]+)\s*=\s*\[/gm;
  let match;
  while ((match = declRe.exec(source)) !== null) {
    const name = match[1];
    const openIndex = match.index + match[0].length - 1;
    const literal = extractBalanced(source, openIndex, '[', ']');
    env[name] = new Function('env', `with (env) { return ${literal}; }`)(env);
    declRe.lastIndex = Math.max(declRe.lastIndex, openIndex + literal.length);
  }

  const { FETCH_JOBS, MODEL_FAMILIES, MODEL_UPSTREAM_SOURCES, VOICE_MODEL_CATEGORIES } = env;
  const REQUIRED = ['FETCH_JOBS', 'MODEL_FAMILIES', 'MODEL_UPSTREAM_SOURCES', 'VOICE_MODEL_CATEGORIES'];
  for (const name of REQUIRED) {
    if (!env[name]) throw new Error(`Catalog is missing ${name}`);
  }

  const categorizeVoiceJob = (job) => {
    if (job.kind === 'support') return 'support';
    if (job.id.startsWith('piper-')) return 'tts';
    if (job.id.startsWith('JVNV') || job.id.endsWith('_o') || job.id === 'Tsukuyomi-chan_o') {
      return 'official-character';
    }
    if (job.id === 'GawrGura_RVC' || job.id === 'CeresFauna_RVC') return 'hololive-class';
    return 'anime-rvc';
  };

  const matchesText = (job, q) => {
    const haystack = [job.id, job.name, job.franchise ?? '', job.credit, job.description, job.license, job.format]
      .join(' ')
      .toLowerCase();
    return q
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean)
      .every((token) => haystack.includes(token));
  };

  const queryFetchJobs = (query = {}) => {
    const family = query.family ? MODEL_FAMILIES.find((f) => f.id === query.family) : undefined;
    return FETCH_JOBS.filter((job) => {
      if (query.kind && job.kind !== query.kind) return false;
      if (query.target && job.target !== query.target) return false;
      if (family && job.kind !== family.kind) return false;
      if (query.family === 'rvc-browser' && !(job.kind === 'voice' && job.target === 'browser')) return false;
      if (query.family === 'rvc-server' && !(job.kind === 'voice' && job.target === 'server')) return false;
      if (query.family === 'tts' && !job.id.startsWith('piper-')) return false;
      if (query.family === 'vrm' && job.kind !== 'avatar') return false;
      if (query.category && categorizeVoiceJob(job) !== query.category) return false;
      if (query.hololiveClass === true && !job.hololiveClass) return false;
      if (query.search && !matchesText(job, query.search.trim())) return false;
      return true;
    });
  };

  const getFetchJobById = (id) => FETCH_JOBS.find((job) => job.id === id);

  const summarizeCatalog = () => ({
    avatars: FETCH_JOBS.filter((j) => j.kind === 'avatar').length,
    voiceModels: FETCH_JOBS.filter((j) => j.kind === 'voice').length,
    hololiveClass: FETCH_JOBS.filter((j) => j.hololiveClass).length,
    browserRvcVoices: FETCH_JOBS.filter(
      (j) => j.kind === 'voice' && j.target === 'browser' && !j.id.startsWith('piper-'),
    ).length,
    serverVoiceModels: FETCH_JOBS.filter((j) => j.kind === 'voice' && j.target === 'server').length,
    ttsVoices: FETCH_JOBS.filter((j) => j.id.startsWith('piper-')).length,
    supportGraphs: FETCH_JOBS.filter((j) => j.kind === 'support').length,
    total: FETCH_JOBS.length,
  });

  return {
    FETCH_JOBS,
    MODEL_FAMILIES,
    MODEL_UPSTREAM_SOURCES,
    VOICE_MODEL_CATEGORIES,
    categorizeVoiceJob,
    getFetchJobById,
    queryFetchJobs,
    summarizeCatalog,
  };
}

// ---------------------------------------------------------------------------
// CLI parsing
// ---------------------------------------------------------------------------

function parseArgs(argv) {
  const opts = {
    list: false,
    check: false,
    json: false,
    help: false,
    hololiveClass: false,
    ids: [],
    kind: undefined,
    target: undefined,
    category: undefined,
    search: undefined,
    out: 'models',
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    switch (arg) {
      case '--list':
        opts.list = true;
        break;
      case '--check':
        opts.check = true;
        break;
      case '--json':
        opts.json = true;
        break;
      case '--help':
      case '-h':
        opts.help = true;
        break;
      case '--hololive-class':
        opts.hololiveClass = true;
        break;
      case '--id':
        opts.ids.push(argv[++i]);
        break;
      case '--kind':
        opts.kind = argv[++i];
        break;
      case '--target':
        opts.target = argv[++i];
        break;
      case '--category':
        opts.category = argv[++i];
        break;
      case '--search':
        opts.search = argv[++i];
        break;
      case '--out':
        opts.out = argv[++i];
        break;
      default:
        console.error(`Unknown flag: ${arg}`);
        process.exitCode = 2;
    }
  }
  return opts;
}

// ---------------------------------------------------------------------------
// GitHub API fallback — when a CDN/GitHub-hosted asset is not directly
// reachable (corporate proxy, ISP block), re-resolve it through api.github.com.
// ---------------------------------------------------------------------------

const GITHUB_BLOB_RE = /^https:\/\/(?:cdn\.jsdelivr\.net\/gh|raw\.githubusercontent\.com)\/([^/@]+)\/([^/@]+)(?:@([^/]+)|\/([^/]+))\/(.+)$/;

async function resolveGithubFallback(url) {
  const match = GITHUB_BLOB_RE.exec(url);
  if (!match) return null;
  const [, owner, repo, jsdelivrRef, rawRef, path] = match;
  const ref = jsdelivrRef || rawRef;
  const meta = await requestJson(
    `https://api.github.com/repos/${owner}/${repo}/contents/${encodeURI(path)}?ref=${encodeURIComponent(ref)}`,
  );
  if (meta && meta.type === 'file' && typeof meta.url === 'string') {
    // `url` is e.g. https://api.github.com/repos/o/r/git/blobs/sha — fetch as raw media
    return { url: meta.url, headers: { Accept: 'application/vnd.github.raw' } };
  }
  return null;
}

async function requestJson(url, headers = {}) {
  try {
    const res = await fetch(url, {
      headers: { 'User-Agent': 'kagevox-fetch-models', Accept: 'application/vnd.github+json', ...headers },
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Network helpers
// ---------------------------------------------------------------------------

async function probe(url, extraHeaders = {}) {
  for (const method of ['HEAD', 'GET']) {
    try {
      const res = await fetch(url, {
        method,
        headers: method === 'GET' ? { Range: 'bytes=0-0', ...extraHeaders } : extraHeaders,
      });
      if (res.ok || res.status === 206) {
        const len = res.headers.get('content-length') ?? res.headers.get('content-range');
        const match = len?.match(/\/(\d+)$/) ?? len?.match(/^(\d+)$/);
        return { ok: true, status: res.status, sizeBytes: match ? Number(match[1]) : null };
      }
      if (method === 'GET') return { ok: false, status: res.status, sizeBytes: null };
    } catch (err) {
      if (method === 'GET') return { ok: false, status: 0, error: String(err) };
    }
  }
  return { ok: false, status: 0, sizeBytes: null };
}

async function download(url, dest) {
  let res = null;
  try {
    res = await fetch(url);
  } catch {
    res = null;
  }
  if (!res || !res.ok) {
    const fallback = await resolveGithubFallback(url);
    if (fallback) {
      console.log('    direct CDN unreachable — retrying through the GitHub API…');
      res = await fetch(fallback.url, { headers: fallback.headers });
    }
  }
  if (!res || !res.ok) throw new Error(res ? `HTTP ${res.status}` : 'network unreachable');
  const total = Number(res.headers.get('content-length') ?? 0);
  await mkdir(dirname(dest), { recursive: true });
  const file = createWriteStream(dest);
  let loaded = 0;
  for await (const chunk of res.body) {
    file.write(chunk);
    loaded += chunk.length;
    if (process.stdout.isTTY && total > 0) {
      const pct = Math.round((loaded / total) * 100);
      process.stdout.write(`\r    ${pct}% (${(loaded / 1048576).toFixed(1)} MB)`);
    }
  }
  await new Promise((resolveStream) => file.end(resolveStream));
  if (process.stdout.isTTY) process.stdout.write('\r');
  return loaded;
}

const human = (bytes) =>
  bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : bytes >= 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${bytes} B`;

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------

const USAGE = `
KageVox model fetcher — downloads 3D avatars and neural voice models.

Reads web/src/studio/modelCatalog.ts so the CLI and the Model Hub UI stay in sync.

USAGE
  node scripts/fetch_models.mjs [options]

OPTIONS
  --list                 List the selected models instead of downloading.
  --id <id>              Fetch one model by id (repeatable).
  --kind <avatar|voice|support>
  --target <browser|server>
  --category <hololive-class|anime-rvc|official-character|tts|support>
  --hololive-class       Only Hololive-class entries.
  --search <text>        Match name / franchise / credit / description.
  --out <dir>            Destination directory (default: models).
  --check                Probe URLs only (HTTP HEAD + ranged GET); save nothing.
  --json                 Machine-readable output (with --list or --check).
  -h, --help             Show this help.

OUTPUT
  models/vrm/<name>.vrm, models/voice/<name>, models/support/<name>

EXAMPLES
  node scripts/fetch_models.mjs --list
  node scripts/fetch_models.mjs --hololive-class
  node scripts/fetch_models.mjs --id GawrGura_RVC --id CeresFauna_RVC
  node scripts/fetch_models.mjs --kind avatar --out models/vrm
  node scripts/fetch_models.mjs --check
`;

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

const opts = parseArgs(process.argv.slice(2));

if (opts.help) {
  console.log(USAGE.trim());
  process.exit(0);
}

const catalog = await loadCatalog();
const summary = catalog.summarizeCatalog();

if (summary.total === 0) {
  console.error('Catalog failed to load.');
  process.exit(1);
}

let jobs;
if (opts.ids.length > 0) {
  jobs = opts.ids.map((id) => {
    const job = catalog.getFetchJobById(id);
    if (!job) {
      console.error(`Unknown model id: ${id}`);
      process.exit(2);
    }
    return job;
  }).filter(Boolean);
} else {
  jobs = catalog.queryFetchJobs({
    kind: opts.kind,
    target: opts.target,
    category: opts.category,
    hololiveClass: opts.hololiveClass || undefined,
    search: opts.search,
  });
}

if (opts.list) {
  if (opts.json) {
    console.log(JSON.stringify({ summary, jobs }, null, 2));
  } else {
    console.log(
      `\nKageVox model catalog — ${summary.avatars} avatars · ${summary.voiceModels} voice models ` +
        `(${summary.hololiveClass} Hololive-class) · ${summary.ttsVoices} TTS · ${summary.supportGraphs} helper graphs\n`,
    );
    for (const job of jobs) {
      const target = job.target === 'server' ? ' [server]' : '';
      console.log(
        `  ${job.kind.padEnd(7)} ${job.id.padEnd(24)} ${job.sizeLabel.padEnd(18)}${target} ${job.name}`,
      );
    }
    console.log('');
  }
  process.exit(process.exitCode ?? 0);
}

console.log(`\nKageVox fetch — ${jobs.length} model(s) selected${opts.check ? ' (HTTP check only)' : ''}\n`);
let ok = 0;
let failed = 0;

for (const job of jobs) {
  const urls = [job.url, ...(job.companions ?? []).map((c) => c.url)];
  const label = `${job.name} (${job.id})`;
  if (opts.check) {
    const results = [];
    for (const url of urls) {
      let result = await probe(url);
      let via = null;
      if (!result.ok) {
        const fallback = await resolveGithubFallback(url);
        if (fallback) {
          const fbProbe = await probe(fallback.url, fallback.headers);
          if (fbProbe.ok) {
            via = 'api.github.com';
            result = { ...fbProbe, ok: true };
          }
        }
      }
      results.push({ url, via, ...result });
    }
    const allOk = results.every((r) => r.ok);
    allOk ? (ok += 1) : (failed += 1);
    if (opts.json) {
      console.log(JSON.stringify({ id: job.id, urls: results, ok: allOk }));
    } else {
      console.log(`${allOk ? '  OK   ' : '  FAIL '} ${label}`);
      for (const r of results) {
        console.log(
          `         ${r.ok ? '200/206' : `ERR ${r.status || ''}`.trim()} ${r.sizeBytes ? human(r.sizeBytes) : ''} ${r.url}`,
        );
      }
    }
    continue;
  }

  const kindDir = job.kind === 'avatar' ? 'vrm' : job.kind;
  try {
    const primaryName = job.url.split('/').pop() ?? job.id;
    const dest = join(ROOT, opts.out, kindDir, primaryName);
    console.log(`  > ${label}`);
    const bytes = await download(job.url, dest);
    const { size } = await stat(dest);
    console.log(`    saved ${human(size)} -> ${dest.replace(`${ROOT}/`, '')}`);
    for (const companion of job.companions ?? []) {
      const cName = companion.url.split('/').pop() ?? companion.label;
      const cDest = join(dirname(dest), cName);
      console.log(`    + companion ${companion.label}`);
      await download(companion.url, cDest);
    }
    ok += 1;
    void bytes;
  } catch (err) {
    failed += 1;
    console.error(`    FAILED ${label}: ${err.message}`);
    if (/certificate|CERT|SSL|TLS/i.test(err.message) && !process.env.NODE_EXTRA_CA_CERTS) {
      console.error(
        '    hint: Node could not verify the upstream TLS chain. Retry with the system CA bundle:\n' +
          '          NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt node scripts/fetch_models.mjs …',
      );
    }
    if (job.fallbackUrl) {
      try {
        console.log('    retrying fallback URL…');
        const fallbackName = job.fallbackUrl.split('/').pop() ?? job.id;
        const fallbackDest = join(ROOT, opts.out, kindDir, fallbackName);
        await download(job.fallbackUrl, fallbackDest);
        console.log(`    saved fallback -> ${fallbackDest.replace(`${ROOT}/`, '')}`);
        ok += 1;
        failed -= 1;
      } catch (fallbackErr) {
        console.error(`    fallback failed: ${fallbackErr.message}`);
      }
    }
    // Remove a half-written partial download if one exists.
    await rm(join(ROOT, opts.out, kindDir, job.url.split('/').pop() ?? job.id), { force: true }).catch(
      () => {},
    );
  }
}

console.log(`\nDone — ${ok} succeeded, ${failed} failed.\n`);
process.exit(failed > 0 ? 1 : 0);
