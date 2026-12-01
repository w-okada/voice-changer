import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');

describe('KageVox Windows Port, Rename & Nullsoft (NSIS) license bundle', () => {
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
      expect(doc).not.toContain('VoiceChangerSetup.exe');
    }
    expect(licenseNotice).toContain('LICENSE-NULLSOFT');
    expect(licenseNotice).toContain('KageVoxSetup.exe');
    expect(licenseNotice).not.toContain('VoiceChangerSetup.exe');
  });

  it('renames Windows PyInstaller spec, NSIS installer, and GitHub Release uploads to KageVox', () => {
    expect(fs.existsSync(path.join(REPO_ROOT, 'KageVox.spec'))).toBe(true);
    expect(fs.existsSync(path.join(REPO_ROOT, 'VoiceChanger.spec'))).toBe(false);
    expect(fs.existsSync(path.join(REPO_ROOT, 'installer', 'VoiceChanger.nsi'))).toBe(false);

    const spec = fs.readFileSync(path.join(REPO_ROOT, 'KageVox.spec'), 'utf8');
    expect(spec).toContain("name='KageVox'");
    expect(spec).toContain('LICENSE-NULLSOFT');

    const workflow = fs.readFileSync(
      path.join(REPO_ROOT, '.github', 'workflows', 'build-exe.yml'),
      'utf8',
    );
    expect(workflow).toContain('pyinstaller KageVox.spec --noconfirm');
    expect(workflow).toContain('dist/KageVoxSetup.exe');
    expect(workflow).toContain('dist/KageVox.exe');
    expect(workflow).not.toContain('VoiceChanger.exe');
    expect(workflow).not.toContain('VoiceChangerSetup.exe');
    expect(workflow).not.toContain('VoiceChanger.spec');
    expect(workflow).not.toContain('VoiceChanger.nsi');

    const installerDir = path.join(REPO_ROOT, 'installer');
    const nsiPath = path.join(installerDir, 'KageVox.nsi');
    expect(fs.existsSync(nsiPath)).toBe(true);
    const content = fs.readFileSync(nsiPath, 'utf8');

    expect(content).toContain('!include "MUI2.nsh"');
    expect(content).toContain('!insertmacro MUI_PAGE_LICENSE "INSTALLER-LICENSE.txt"');
    expect(content).toContain('RequestExecutionLevel user');
    expect(content).toContain('LICENSE-NULLSOFT');
    expect(content).toContain('OutFile "..\\dist\\KageVoxSetup.exe"');
    expect(content).not.toContain('VoiceChanger.exe');

    // Verify every static File directive target exists relative to installer/
    const fileRegex = /^\s*File\s+(?:(?:"\/oname=[^"]+"|\/oname=\S+)\s+)?"([^"$]+)"/gm;
    let match: RegExpExecArray | null;
    while ((match = fileRegex.exec(content)) !== null) {
      const relWinPath = match[1]!;
      if (relWinPath.startsWith('/oname=')) continue;
      const resolved = path.resolve(installerDir, relWinPath.replace(/\\/g, path.sep));
      expect(fs.existsSync(resolved), `KageVox.nsi missing referenced file: ${relWinPath}`).toBe(
        true,
      );
    }
  });

  it('includes Low-End PC launcher & --low-spec server mode for weak hardware', () => {
    const lowEndCmd = fs.readFileSync(
      path.join(REPO_ROOT, 'installer', 'KageVox-LowEnd.cmd'),
      'utf8',
    );
    expect(lowEndCmd).toContain('--low-spec');
    expect(lowEndCmd).toContain('KAGEVOX_LOW_SPEC=1');

    const serverPy = fs.readFileSync(
      path.join(REPO_ROOT, 'server', 'MMVCServerSIO.py'),
      'utf8',
    );
    expect(serverPy).toContain('"--low-spec"');
    expect(serverPy).toContain('KAGEVOX_LOW_SPEC');
  });
});
