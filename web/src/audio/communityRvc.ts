import { createRVC, runPipelineInWorker } from 'rvc-web-runtime';
import { createEngineClient } from '../../vendor/web-rvc/dist/app/engine-client';
import { DEFAULT_CONVERT, DEFAULT_SEPARATE } from '../../vendor/web-rvc/dist/shared/types';
import { encodeWav } from './wavEncoder';

export type CommunityEngine = 'web-rvc' | 'rvc-web-runtime';
export interface CommunityRequest {
  engine: CommunityEngine;
  model: File;
  samples: Float32Array;
  sampleRate: number;
  pitch: number;
  modelSampleRate?: 32000 | 40000 | 48000;
  modelBaseUrl: string;
  contentVec?: File;
  rmvpe?: File;
  index?: File;
  onProgress: (message: string) => void;
}

export const WEB_RVC_MODELS = 'https://huggingface.co/trolley/rvc-webgpu/resolve/0afdab883289224320b56cc8091c66f669c31c56/';

export async function convertWithCommunityEngine(req: CommunityRequest): Promise<Blob> {
  if (!Number.isFinite(req.pitch) || req.pitch < -24 || req.pitch > 24) throw new Error('Pitch must be between -24 and 24 semitones.');
  if (!req.samples.length) throw new Error('The recording is empty.');
  if (req.engine === 'rvc-web-runtime') {
    if (!req.contentVec || !req.rmvpe) throw new Error('Choose ContentVec and RMVPE ONNX files for RVC Web Runtime.');
    const result = await runPipelineInWorker(createRVC(), {
      model: req.model, contentVec: req.contentVec, rmvpe: req.rmvpe, index: req.index,
    }, req.samples, req.sampleRate, {
      onEvent: event => req.onProgress(event.type === 'stage' ? event.stage.replaceAll('_', ' ') : `Chunk ${event.current}/${event.total}`),
    }, {
      pitchShift: req.pitch,
    });
    if (result.state === 'failed' || !result.outputWav) throw new Error(result.errorMessage ?? 'Voice conversion returned no audio.');
    return result.outputWav;
  }

  const engine = createEngineClient();
  try {
    req.onProgress('Preparing Web RVC and model catalog…');
    await engine.init({ backend: 'auto', modelBaseUrl: req.modelBaseUrl });
    const model = await engine.loadRvcModel(req.model);
    if (model.srUnknown) {
      if (!req.modelSampleRate) throw new Error('Select the sample rate for this ONNX voice model.');
      await engine.setOnnxModelSr(model.id, req.modelSampleRate);
    }
    const index = req.index ? await engine.loadIndex(req.index) : undefined;
    const inputId = await engine.setInput({
      sr: req.sampleRate, l: req.samples.slice(), r: req.samples.slice(),
    }, { name: 'KageVox recording', size: req.samples.byteLength, lastModified: 0 });
    const job = {
      inputId, mode: 'voice' as const, modelId: model.id, indexId: index?.id ?? model.indexId,
      separate: DEFAULT_SEPARATE, convert: { ...DEFAULT_CONVERT, f0UpKey: req.pitch },
    };
    const plan = await engine.plan(job);
    await engine.download(plan.filter(item => !item.cached).map(item => item.id), p => req.onProgress(`${p.stage}: ${p.done}/${p.total}`));
    const result = await engine.run(job, p => req.onProgress(`${p.stage}: ${p.done}/${p.total}${p.backend ? ` (${p.backend})` : ''}`));
    return encodeWav(result.converted.data, result.converted.sr);
  } finally {
    engine.terminate();
  }
}
