// 画面の「ライセンス情報」と同じ内容 (public/licenses.json) を、配布物に入れるテキストにする。
//   node licenses-text.mjs <licenses.json> > THIRD-PARTY-LICENSES.txt
import { readFileSync } from "node:fs";

const data = JSON.parse(readFileSync(process.argv[2], "utf8"));
const line = "=".repeat(78);
const out = [
  "VCClient: third-party software",
  "",
  "This application includes, or downloads on request, the software listed below.",
  "Each entry is followed by its license text. Identical texts are printed once and",
  "referred to by number afterwards.",
  "",
];
const printed = new Map();
for (const p of data.packages) {
  out.push(line, `${p.name}${p.version ? ` ${p.version}` : ""}`, `License: ${p.license}`);
  if (p.url) out.push(p.url);
  if (p.text === undefined || p.text === null || p.text < 0) out.push("");
  else if (printed.has(p.text)) out.push(`(license text: the same as [${printed.get(p.text)}])`, "");
  else {
    printed.set(p.text, printed.size + 1);
    out.push(`[${printed.size}]`, "", data.texts[p.text], "");
  }
}
process.stdout.write(out.join("\n"));
