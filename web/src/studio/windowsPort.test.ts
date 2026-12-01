import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');

describe('KageVox Windows Port & Nullsoft (NSIS) license bundle', () => {
  it('ships complete Nullsoft Scriptable Install System (NSIS) licenses at root, web public, and installer', () => {
    const rootNullsoft = fs.readFileSync(path.join(REPO_ROOT, 'LICENSE-NULLSOFT'), 'utf8');
    const publicNullsoft = fs.readFileSync(
      path.join(REPO_ROOT, 'web', 'public', 'LICENSE-NULLSOFT.txt'),
      'utf8',
    );
    const installerLicense = fs.readFileSync(
      path.join(REPO_ROOT, 'installer', 'INSTALLER-LICENSE.txt'),
      'utf8',
    );
    const licenseNotice = fs.readFileSync(path.join(REPO_ROOT, 'LICENSE-NOTICE'), 'utf8');

    expect(publicNullsoft).toBe(rootNullsoft);
    for (const doc of [rootNullsoft, installerLicense]) {
      expect(doc).toContain('Nullsoft Scriptable Install System (NSIS)');
      expect(doc).toContain('zlib/libpng');
      expect(doc).toContain('Modern UI 2');
      expect(doc).toContain('bzip2');
      expect(doc).toContain('LZMA SDK');
    }
    expect(licenseNotice).toContain('LICENSE-NULLSOFT');
  });

  it('validates KageVox.nsi and VoiceChanger.nsi Nullsoft installer scripts and referenced files', () => {
    const installerDir = path.join(REPO_ROOT, 'installer');
    for (const nsiName of ['KageVox.nsi', 'VoiceChanger.nsi']) {
      const nsiPath = path.join(installerDir, nsiName);
      expect(fs.existsSync(nsiPath)).toBe(true);
      const content = fs.readFileSync(nsiPath, 'utf8');

      expect(content).toContain('!include "MUI2.nsh"');
      expect(content).toContain('!insertmacro MUI_PAGE_LICENSE "INSTALLER-LICENSE.txt"');
      expect(content).toContain('RequestExecutionLevel user');
      expect(content).toContain('LICENSE-NULLSOFT');

      // Verify every static File directive target exists relative to installer/
      const fileRegex = /^\s*File\s+(?:(?:"\/oname=[^"]+"|\/oname=\S+)\s+)?"([^"$]+)"/gm;
      let match: RegExpExecArray | null;
      while ((match = fileRegex.exec(content)) !== null) {
        const relWinPath = match[1]!;
        if (relWinPath.startsWith('/oname=')) continue;
        const resolved = path.resolve(installerDir, relWinPath.replace(/\\/g, path.sep));
        expect(fs.existsSync(resolved), `${nsiName} missing referenced file: ${relWinPath}`).toBe(
          true,
        );
      }
    }
  });
});
