import { describe, expect, it } from 'vitest';
import { CURATED_AI_MODELS } from '../api/vcServerClient';
import { VOICE_PRESETS } from '../audio/dspCore';
import { BROWSER_ONNX_MODELS } from '../audio/onnxRvcEngine';
import {
  FETCH_JOBS,
  MODEL_FAMILIES,
  MODEL_UPSTREAM_SOURCES,
  VOICE_MODEL_CATEGORIES,
  categorizeVoiceJob,
  getFetchJobById,
  groupVoiceModelsByCategory,
  queryFetchJobs,
  summarizeCatalog,
} from './modelCatalog';
import { BUILTIN_VRM_MODELS, getBuiltInVrmById } from './vrmCatalog';
import { CHARACTER_PERSONAS } from './characterPersonas';

describe('KageVox Model Hub fetch catalog', () => {
  it('exposes every fetch job with an HTTPS URL and a license/credit attribution', () => {
    expect(FETCH_JOBS.length).toBeGreaterThanOrEqual(30);
    for (const job of FETCH_JOBS) {
      expect(job.url.startsWith('https://'), `${job.id} url`).toBe(true);
      expect(job.license.length, `${job.id} license`).toBeGreaterThan(0);
      expect(job.credit.length, `${job.id} credit`).toBeGreaterThan(0);
      expect(job.description.length, `${job.id} description`).toBeGreaterThan(0);
      if (job.fallbackUrl) {
        expect(job.fallbackUrl.startsWith('https://'), `${job.id} fallback`).toBe(true);
      }
      for (const companion of job.companions ?? []) {
        expect(companion.url.startsWith('https://'), `${job.id}/${companion.label}`).toBe(true);
      }
    }
    expect(new Set(FETCH_JOBS.map((j) => j.id)).size).toBe(FETCH_JOBS.length);
  });

  it('models the full Hololive-class stream stack: rigs + voices + helpers', () => {
    const summary = summarizeCatalog();
    expect(summary.avatars).toBeGreaterThanOrEqual(11);
    expect(summary.voiceModels).toBeGreaterThanOrEqual(15);
    // Hololive-class covers the VRM rigs, in-browser RVC voices and the two fan RVC models.
    expect(summary.hololiveClass).toBeGreaterThanOrEqual(20);
    expect(summary.browserVoiceModels).toBeGreaterThanOrEqual(9);
    expect(summary.serverVoiceModels).toBeGreaterThanOrEqual(9);
    expect(summary.ttsVoices).toBeGreaterThanOrEqual(3);
    expect(summary.supportGraphs).toBe(2);
    expect(summary.total).toBe(FETCH_JOBS.length);

    const hololiveVoices = queryFetchJobs({ kind: 'voice', hololiveClass: true });
    expect(hololiveVoices.some((job) => job.id === 'GawrGura_RVC')).toBe(true);
    expect(hololiveVoices.some((job) => job.id === 'CeresFauna_RVC')).toBe(true);
  });

  it('keeps the Model Hub, Voice Deck and server catalog in lockstep', () => {
    const browserIds = queryFetchJobs({ kind: 'voice', target: 'browser' })
      .filter((j) => j.id.endsWith('_o'))
      .map((j) => j.id);
    expect(BROWSER_ONNX_MODELS.map((m) => m.id)).toEqual(browserIds);

    const serverIds = queryFetchJobs({ kind: 'voice', target: 'server' }).map((j) => j.id);
    expect(CURATED_AI_MODELS.map((m) => m.id)).toEqual(serverIds);

    const vrmIds = queryFetchJobs({ kind: 'avatar' }).map((j) => j.id);
    expect(BUILTIN_VRM_MODELS.map((m) => m.id)).toEqual(vrmIds);

    for (const model of BROWSER_ONNX_MODELS) {
      const job = getFetchJobById(model.id);
      expect(job?.url).toBe(model.modelUrl);
      expect(job?.sampleRate).toBe(model.sampleRate);
    }
  });

  it('resolves every persona rig, ONNX voice, DSP preset and server checkpoint', () => {
    const dspIds = new Set(VOICE_PRESETS.map((p) => p.id));
    for (const persona of CHARACTER_PERSONAS) {
      expect(getBuiltInVrmById(persona.vrmModelId), `${persona.id} rig`).toBeDefined();
      expect(BROWSER_ONNX_MODELS.some((m) => m.id === persona.onnxModelId), `${persona.id} onnx`).toBe(
        true,
      );
      expect(dspIds.has(persona.dspPresetId), `${persona.id} dsp`).toBe(true);
      if (persona.serverSampleId) {
        expect(CURATED_AI_MODELS.some((m) => m.id === persona.serverSampleId)).toBe(true);
      }
    }
  });

  it('groups voice models into the Voice Model categories and supports search', () => {
    const groups = groupVoiceModelsByCategory();
    for (const meta of VOICE_MODEL_CATEGORIES) {
      expect(Array.isArray(groups[meta.id])).toBe(true);
    }
    expect(groups['hololive-class'].length).toBeGreaterThanOrEqual(2);
    expect(groups.tts.length).toBeGreaterThanOrEqual(3);
    expect(groups.support.length).toBe(2);

    const gura = queryFetchJobs({ search: 'gura' });
    expect(gura.map((j) => j.id)).toContain('GawrGura_RVC');
    const jvnv = queryFetchJobs({ search: 'jvnv female' });
    expect(jvnv.map((j) => j.id).sort()).toEqual(['JVNV_F1_o', 'JVNV_F2_o']);
    expect(queryFetchJobs({ family: 'tts' }).every((j) => j.id.startsWith('piper-'))).toBe(true);
    expect(categorizeVoiceJob(getFetchJobById('GawrGura_RVC')!)).toBe('hololive-class');
    expect(categorizeVoiceJob(getFetchJobById('Tsukuyomi-chan_o')!)).toBe('official-character');
  });

  it('documents every upstream source with CORS + license notes', () => {
    expect(MODEL_UPSTREAM_SOURCES.length).toBeGreaterThanOrEqual(7);
    for (const source of MODEL_UPSTREAM_SOURCES) {
      expect(source.baseUrl.startsWith('https://')).toBe(true);
      expect(source.licenseNote.length).toBeGreaterThan(0);
      expect(source.cors).toBe(true);
    }
    expect(MODEL_FAMILIES.map((f) => f.id)).toEqual([
      'vrm',
      'rvc-browser',
      'rvc-server',
      'tts',
      'support',
    ]);
    expect(MODEL_FAMILIES.find((f) => f.id === 'vrm')!.count()).toBe(BUILTIN_VRM_MODELS.length);
  });
});
