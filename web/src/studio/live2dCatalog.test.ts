import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { zipSync } from 'fflate';
import { describe, expect, it } from 'vitest';
import { CHARACTER_PERSONAS } from './characterPersonas';
import {
  BUILTIN_LIVE2D_MODELS,
  getBuiltInLive2DById,
  isValidMoc3Bytes,
  loadLive2DBundleFromZipBytes,
  parseVTubeStudioConfig,
} from './live2dCatalog';

function makeDummyMoc3Bytes(size = 128): Uint8Array {
  const bytes = new Uint8Array(size);
  // "MOC3" magic header (0x4D, 0x4F, 0x43, 0x33)
  bytes[0] = 0x4d;
  bytes[1] = 0x4f;
  bytes[2] = 0x43;
  bytes[3] = 0x33;
  return bytes;
}

describe('live2dCatalog & VTube Studio bundle loader', () => {
  it('exposes verified bundled & CDN Live2D Cubism models', () => {
    expect(BUILTIN_LIVE2D_MODELS.length).toBe(15);
    const ids = new Set<string>();
    for (const m of BUILTIN_LIVE2D_MODELS) {
      expect(ids.has(m.id)).toBe(false);
      ids.add(m.id);
      if (m.url.startsWith('./live2d/models/')) {
        const diskPath = path.resolve(__dirname, '../../public', m.url.slice(2));
        expect(fs.existsSync(diskPath), `Missing bundled Live2D archive ${diskPath}`).toBe(true);
        const raw = new Uint8Array(fs.readFileSync(diskPath));
        const bundle = loadLive2DBundleFromZipBytes(raw, m.name);
        expect(bundle.mocBytes.byteLength).toBeGreaterThan(1024);
        expect(bundle.textureBlobs.length).toBeGreaterThan(0);
      } else {
        expect(m.url).toMatch(/^https:\/\/cdn\.jsdelivr\.net\/gh\/Live2D\/CubismWebSamples@develop\/.+\.model3\.json$/);
        expect(m.fallbackUrl).toMatch(/^https:\/\/raw\.githubusercontent\.com\/Live2D\/CubismWebSamples\/develop\/.+\.model3\.json$/);
      }
      expect(getBuiltInLive2DById(m.id)).toBe(m);
    }
  });

  it('pairs every CharacterPersona with a valid built-in Live2D model', () => {
    for (const persona of CHARACTER_PERSONAS) {
      const l2d = getBuiltInLive2DById(persona.live2dModelId);
      expect(l2d, `Missing Live2D model for persona ${persona.id}`).toBeDefined();
    }
  });

  it('validates MOC3 binary headers and rejects HTML error payloads', () => {
    const valid = makeDummyMoc3Bytes(128);
    expect(isValidMoc3Bytes(valid.buffer as ArrayBuffer)).toBe(true);

    const html404 = new TextEncoder().encode(
      '<!DOCTYPE html><html><body>404 Not Found — padding to exceed 64 bytes easily</body></html>',
    );
    expect(isValidMoc3Bytes(html404.buffer as ArrayBuffer)).toBe(false);
    expect(isValidMoc3Bytes(new ArrayBuffer(16))).toBe(false);
  });

  it('parses VTube Studio .vtube.json parameter mappings and expression hotkeys', () => {
    const vtubeJson = {
      Version: 1,
      Name: 'Akari VTS Pro',
      FileReferences: {
        Model: 'Akari.model3.json',
      },
      ParameterSettings: [
        {
          Input: 'FaceAngleX',
          OutputLive2D: 'ParamCustomHeadX',
          InputRangeLower: -30,
          InputRangeUpper: 30,
          OutputRangeLower: -25,
          OutputRangeUpper: 25,
          Smoothing: 12,
        },
        {
          Input: 'VoiceVolumePlusMouthOpen',
          OutputLive2D: 'ParamCustomJaw',
          InputRangeLower: 0,
          InputRangeUpper: 1,
          OutputRangeLower: 0,
          OutputRangeUpper: 1.2,
          Smoothing: 5,
        },
      ],
      Hotkeys: [
        {
          Name: 'Starry Eyes',
          Action: 'ToggleExpression',
          File: 'expressions/starry.exp3.json',
        },
      ],
    };

    const parsed = parseVTubeStudioConfig(vtubeJson);
    expect(parsed).not.toBeNull();
    expect(parsed?.name).toBe('Akari VTS Pro');
    expect(parsed?.modelFile).toBe('Akari.model3.json');
    expect(parsed?.parameterMappings).toHaveLength(2);
    expect(parsed?.parameterMappings[0]?.outputLive2D).toBe('ParamCustomHeadX');
    expect(parsed?.expressionFiles).toEqual([
      { name: 'Starry Eyes', file: 'expressions/starry.exp3.json' },
    ]);
  });

  it('unpacks a nested VTube Studio .zip archive with .vtube.json, .model3.json, .moc3, physics, and expressions', () => {
    const enc = (obj: unknown) => new TextEncoder().encode(JSON.stringify(obj));

    const zipBytes = zipSync({
      '__MACOSX/._Akari.model3.json': new Uint8Array([0, 1, 2]),
      'AkariVTS/Akari.vtube.json': enc({
        Name: 'Akari Shrine',
        FileReferences: { Model: 'runtime/Akari.model3.json' },
        ParameterSettings: [
          {
            Input: 'MouthOpen',
            OutputLive2D: 'ParamMouthOpenY',
            InputRangeLower: 0,
            InputRangeUpper: 1,
            OutputRangeLower: 0,
            OutputRangeUpper: 1,
          },
        ],
        Hotkeys: [
          {
            Name: 'Blush',
            Action: 'ToggleExpression',
            File: 'exp/blush.exp3.json',
          },
        ],
      }),
      'AkariVTS/runtime/Akari.model3.json': enc({
        Version: 3,
        FileReferences: {
          Moc: 'Akari.moc3',
          Textures: ['Akari.2048/texture_00.png'],
          Physics: 'Akari.physics3.json',
          Pose: 'Akari.pose3.json',
        },
        Groups: [
          { Target: 'Parameter', Name: 'LipSync', Ids: ['ParamMouthOpenY'] },
          { Target: 'Parameter', Name: 'EyeBlink', Ids: ['ParamEyeLOpen', 'ParamEyeROpen'] },
        ],
      }),
      'AkariVTS/runtime/Akari.moc3': makeDummyMoc3Bytes(256),
      'AkariVTS/runtime/Akari.2048/texture_00.png': new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
      'AkariVTS/runtime/Akari.physics3.json': enc({
        Version: 3,
        Meta: { Fps: 60 },
        PhysicsSettings: [],
      }),
      'AkariVTS/runtime/Akari.pose3.json': enc({
        Groups: [[{ Id: 'PartArmA' }, { Id: 'PartArmB' }]],
      }),
      'AkariVTS/runtime/exp/blush.exp3.json': enc({
        FadeInTime: 0.25,
        Parameters: [{ Id: 'ParamCheek', Value: 1, Blend: 'Add' }],
      }),
    });

    const bundle = loadLive2DBundleFromZipBytes(zipBytes, 'AkariVTS.zip');
    expect(bundle.name).toBe('Akari Shrine');
    expect(bundle.mocBytes.byteLength).toBe(256);
    expect(bundle.textureBlobs).toHaveLength(1);
    expect(bundle.physicsJson?.Meta?.Fps).toBe(60);
    expect(bundle.poseJson?.Groups).toHaveLength(1);
    expect(bundle.expressions).toHaveLength(1);
    expect(bundle.expressions[0]?.name).toBe('Blush');
    expect(bundle.vtubeConfig?.parameterMappings).toHaveLength(1);
    expect(bundle.lipSyncParamIds).toEqual(['ParamMouthOpenY']);
  });

  it('decodes non-UTF8 GBK/GB18030 ZIP entry filenames cleanly (Chinese VTube Studio packs)', () => {
    const mocBytes = new Uint8Array(64);
    mocBytes.set([0x4d, 0x4f, 0x43, 0x33], 0); // "MOC3"
    const pngStub = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    // GBK bytes for "椿" are 0xB4 0xBB -> Latin-1 mojibake "\xB4\xBB" when ZIP lacks UTF-8 flag
    const gbkName = '\u00b4\u00bb';
    const zipBytes = zipSync({
      [`${gbkName}/${gbkName}.model3.json`]: new TextEncoder().encode(
        JSON.stringify({
          Version: 3,
          FileReferences: {
            Moc: '椿.moc3',
            Textures: ['椿.4096/texture_00.png'],
          },
        }),
      ),
      [`${gbkName}/${gbkName}.moc3`]: mocBytes,
      [`${gbkName}/${gbkName}.4096/texture_00.png`]: pngStub,
      [`${gbkName}/EXP3/blush.exp3.json`]: new TextEncoder().encode(
        JSON.stringify({ Type: 'Live2D Expression', Parameters: [{ Id: 'ParamCheek', Value: 1, Blend: 'Add' }] }),
      ),
    });

    const bundle = loadLive2DBundleFromZipBytes(zipBytes, '11月椿.zip');
    expect(bundle.mocBytes.byteLength).toBe(64);
    expect(bundle.textureBlobs).toHaveLength(1);
    expect(bundle.expressions).toHaveLength(1);
  });

  it('gives a clear upgrade error when given a legacy Cubism 2.1 (.moc / .model.json) zip', () => {
    const zipBytes = zipSync({
      'legacy/shizuku.model.json': new TextEncoder().encode('{"model":"shizuku.moc"}'),
      'legacy/shizuku.moc': new Uint8Array([1, 2, 3, 4]),
    });
    expect(() => loadLive2DBundleFromZipBytes(zipBytes, 'shizuku.zip')).toThrow(/Cubism 2\.1/);
  });

  it('ships a valid redistributable Live2DCubismCore v5 WASM runtime in public/live2d', async () => {
    const corePath = path.resolve(__dirname, '../../public/live2d/live2dcubismcore.min.js');
    expect(fs.existsSync(corePath)).toBe(true);
    const code = fs.readFileSync(corePath, 'utf8');

    const sandbox: Record<string, unknown> = {
      console,
      Math,
      Date,
      WebAssembly,
      Uint8Array,
      Int8Array,
      Uint16Array,
      Int16Array,
      Uint32Array,
      Int32Array,
      Float32Array,
      Float64Array,
      ArrayBuffer,
      DataView,
      TextDecoder,
      TextEncoder,
      setTimeout,
      clearTimeout,
      atob: (b64: string) => Buffer.from(b64, 'base64').toString('binary'),
    };
    sandbox.self = sandbox;
    sandbox.globalThis = sandbox;
    vm.createContext(sandbox);
    vm.runInContext(code, sandbox);

    // Wait briefly for embedded base64 WASM instantiation
    for (let i = 0; i < 40; i++) {
      try {
        const core = sandbox.Live2DCubismCore as
          | { Version?: { csmGetVersion: () => number } }
          | undefined;
        const ver = core?.Version?.csmGetVersion() ?? 0;
        if (ver > 0) {
          expect(ver).toBeGreaterThanOrEqual(0x05000000);
          return;
        }
      } catch {
        // Emscripten WASM exports not yet bound on tick 0 — wait 15ms
      }
      await new Promise((r) => setTimeout(r, 15));
    }
    throw new Error('Live2DCubismCore WASM failed to initialize in test VM');
  });
});
