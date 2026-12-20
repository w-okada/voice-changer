// 配布物に入るソフトウェアのライセンス一覧 (public/licenses.json) を作る。
//
//   node tools/gen-licenses.mjs
//
// 依存を増やしたり更新したりしたら実行し直して、結果をコミットする。
// 対象:
//   - Rust: vcclient-server とデスクトップ版 (src-tauri) に実行時に入る crate (全 OS 分。ビルド時だけの依存と手続きマクロは除く)
//   - npm: package.json の dependencies とその先 (devDependencies は除く)
//   - tools/licenses-extra/*.json: 上の 2 つに出てこないもの (移植元の実装、Windows 版に静的リンクするランタイム、
//     同梱はしないが利用者の指示で取得する NVIDIA のライブラリ)
//   - tools/licenses-extra/fill/: crate の中にライセンスのファイルが無いものの文面 (index.json が crate 名との対応)
// crate の取得元 (crates.io) へ接続することがある (ほかの OS 向けの crate の情報を得るため)。
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync, realpathSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const gui = join(dirname(fileURLToPath(import.meta.url)), "..");
const LICENSE_FILE = /^(licen[cs]e|copying|notice|unlicense)/i;

/** フォルダ直下のライセンス文のファイルを、名前順に 1 つの文にまとめる。 */
function licenseText(dir) {
  const files = readdirSync(dir, { withFileTypes: true })
    .filter((f) => f.isFile() && LICENSE_FILE.test(f.name))
    .map((f) => f.name)
    .sort();
  return files
    .map((name) => {
      const body = readFileSync(join(dir, name), "utf8").replace(/\r\n/g, "\n").trim();
      return files.length > 1 ? `--- ${name} ---\n${body}` : body;
    })
    .join("\n\n");
}

function rustPackages(manifest) {
  const meta = JSON.parse(
    execFileSync("cargo", ["metadata", "--format-version", "1", "--manifest-path", manifest], {
      maxBuffer: 1 << 28,
    }),
  );
  const byId = new Map(meta.packages.map((p) => [p.id, p]));
  const nodes = new Map(meta.resolve.nodes.map((n) => [n.id, n]));
  const isProcMacro = (p) => p.targets.some((t) => t.kind.includes("proc-macro"));
  const seen = new Set();
  const walk = (id) => {
    if (seen.has(id)) return;
    seen.add(id);
    for (const dep of nodes.get(id).deps) {
      // 実行ファイルに入るのは通常の依存だけ (kind が null)。手続きマクロはコンパイル時に動くだけなので、その先も辿らない
      if (!dep.dep_kinds.some((k) => k.kind === null)) continue;
      if (isProcMacro(byId.get(dep.pkg))) continue;
      walk(dep.pkg);
    }
  };
  walk(meta.resolve.root);
  return [...seen]
    .map((id) => byId.get(id))
    .filter((p) => p.source !== null) // このリポジトリの crate は除く
    .map((p) => ({
      name: p.name,
      version: p.version,
      license: p.license ?? "",
      url: p.repository ?? p.homepage ?? "",
      text: licenseText(dirname(p.manifest_path)),
    }));
}

function npmPackages() {
  const out = new Map();
  const walk = (name, from) => {
    const dir = realpathSync(join(from, "node_modules", name));
    const pkg = JSON.parse(readFileSync(join(dir, "package.json"), "utf8"));
    const key = `${pkg.name}@${pkg.version}`;
    if (out.has(key)) return;
    const repo = typeof pkg.repository === "string" ? pkg.repository : (pkg.repository?.url ?? "");
    out.set(key, {
      name: pkg.name,
      version: pkg.version,
      license: pkg.license ?? "",
      url: repo.replace(/^git\+/, "").replace(/\.git$/, "") || (pkg.homepage ?? ""),
      text: licenseText(dir),
    });
    // pnpm の配置: 依存は、実体のフォルダの隣 (…/node_modules/) に並ぶ
    const base = join(dir, ...name.split("/").map(() => ".."), "..");
    for (const dep of Object.keys(pkg.dependencies ?? {}))
      walk(dep, existsSync(join(dir, "node_modules", dep)) ? dir : base);
  };
  const root = JSON.parse(readFileSync(join(gui, "package.json"), "utf8"));
  for (const dep of Object.keys(root.dependencies ?? {})) walk(dep, gui);
  return [...out.values()];
}

function extraPackages() {
  const dir = join(gui, "tools", "licenses-extra");
  return readdirSync(dir)
    .filter((f) => f.endsWith(".json"))
    .sort()
    .map((f) => {
      const item = JSON.parse(readFileSync(join(dir, f), "utf8"));
      return { ...item, text: readFileSync(join(dir, item.text), "utf8").trim() };
    });
}

// crate の中にライセンスのファイルが無いものは、上流のリポジトリから取っておいた文面 (tools/licenses-extra/fill/) で補う
const fillDir = join(gui, "tools", "licenses-extra", "fill");
const fill = JSON.parse(readFileSync(join(fillDir, "index.json"), "utf8"));
const filled = (p) =>
  p.text || !fill[p.name] ? p : { ...p, text: readFileSync(join(fillDir, fill[p.name]), "utf8").trim() };

const all = new Map();
for (const p of [
  ...extraPackages(),
  ...npmPackages(),
  ...rustPackages(join(gui, "..", "vcclient-server", "Cargo.toml")),
  ...rustPackages(join(gui, "src-tauri", "Cargo.toml")),
])
  all.set(`${p.name}@${p.version}`, filled(p));

// 同じ文面は 1 回だけ持つ (MIT や Apache-2.0 の文は多くの crate で同じ)
const texts = [];
const index = new Map();
const extras = new Set(extraPackages().map((p) => p.name));
const packages = [...all.values()]
  .sort(
    (a, b) =>
      Number(extras.has(b.name)) - Number(extras.has(a.name)) ||
      a.name.localeCompare(b.name, "en") ||
      a.version.localeCompare(b.version, "en"),
  )
  .map((p) => {
    let text = -1;
    if (p.text) {
      if (!index.has(p.text)) index.set(p.text, texts.push(p.text) - 1);
      text = index.get(p.text);
    }
    return { name: p.name, version: p.version, license: p.license, url: p.url, text };
  });

// このアプリ自身のライセンス (リポジトリの直下の LICENSE)。無ければ空
const appFile = join(gui, "..", "..", "..", "LICENSE");
const app = existsSync(appFile) ? readFileSync(appFile, "utf8").trim() : "";
const missing = packages.filter((p) => p.text < 0 || !p.license);
writeFileSync(join(gui, "public", "licenses.json"), JSON.stringify({ app, packages, texts }) + "\n");
console.log(`${packages.length} packages, ${texts.length} texts`);
if (missing.length > 0)
  console.log(`without a license name or text: ${missing.map((p) => `${p.name}@${p.version}`).join(", ")}`);
