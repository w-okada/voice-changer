import { afterEach, describe, expect, it, vi } from 'vitest';
import { convertWithCommunityEngine } from './communityRvc';
import { createEngineClient } from '../../vendor/web-rvc/dist/app/engine-client';
import { runPipelineInWorker } from 'rvc-web-runtime';
vi.mock('../../vendor/web-rvc/dist/app/engine-client', () => ({ createEngineClient: vi.fn() }));
vi.mock('rvc-web-runtime', () => ({ createRVC: () => ({}), runPipelineInWorker: vi.fn() }));
const request = () => ({
  engine: 'web-rvc' as const, model: {} as File, samples: new Float32Array([0.1, -0.1]),
  sampleRate: 16000, pitch: 3, modelSampleRate: 40000 as const,
  modelBaseUrl: 'https://example.com/models/', onProgress: vi.fn(),
});
const worker = () => ({
  init: vi.fn().mockResolvedValue({}), loadRvcModel: vi.fn().mockResolvedValue({ id: 'voice', srUnknown: true }),
  setOnnxModelSr: vi.fn(), setInput: vi.fn().mockResolvedValue('input'),
  plan: vi.fn().mockResolvedValue([{ id: 'contentvec', cached: false }, { id: 'rmvpe', cached: true }]),
  download: vi.fn(), run: vi.fn().mockResolvedValue({ converted: { data: new Float32Array([0.2]), sr: 40000 } }),
  terminate: vi.fn(),
});
afterEach(() => vi.clearAllMocks());
describe('community engine adapters', () => {
  it('runs Web RVC with catalog planning, voice-only mode, sample rate and WAV output', async () => {
    const engine = worker();
    vi.mocked(createEngineClient).mockReturnValue(engine as unknown as ReturnType<typeof createEngineClient>);
    const req = request();
    const output = await convertWithCommunityEngine(req);
    expect(output.type).toBe('audio/wav');
    expect(engine.init).toHaveBeenCalledWith({ backend: 'auto', modelBaseUrl: req.modelBaseUrl });
    expect(engine.setOnnxModelSr).toHaveBeenCalledWith('voice', 40000);
    expect(engine.download).toHaveBeenCalledWith(['contentvec'], expect.any(Function));
    expect(engine.run).toHaveBeenCalledWith(expect.objectContaining({ mode: 'voice', convert: expect.objectContaining({ f0UpKey: 3 }) }), expect.any(Function));
    expect(engine.terminate).toHaveBeenCalledOnce();
    expect(req.samples.length).toBe(2);
  });
  it('terminates Web RVC on model failure', async () => {
    const engine = worker(); engine.loadRvcModel.mockRejectedValue(new Error('bad model'));
    vi.mocked(createEngineClient).mockReturnValue(engine as unknown as ReturnType<typeof createEngineClient>);
    await expect(convertWithCommunityEngine(request())).rejects.toThrow('bad model');
    expect(engine.terminate).toHaveBeenCalledOnce();
  });
  it('requires Runtime helper models before starting a worker', async () => {
    await expect(convertWithCommunityEngine({ ...request(), engine: 'rvc-web-runtime' })).rejects.toThrow('ContentVec');
    expect(runPipelineInWorker).not.toHaveBeenCalled();
  });
  it('runs the published Runtime pipeline and returns its WAV', async () => {
    const wav = new Blob(['wave'], { type: 'audio/wav' });
    vi.mocked(runPipelineInWorker).mockResolvedValue({ state: 'success', outputWav: wav });
    const output = await convertWithCommunityEngine({ ...request(), engine: 'rvc-web-runtime', contentVec: {} as File, rmvpe: {} as File });
    expect(output).toBe(wav);
    expect(runPipelineInWorker).toHaveBeenCalledWith(expect.anything(), expect.anything(), expect.any(Float32Array), 16000, expect.anything(), expect.objectContaining({ pitchShift: 3 }));
  });
  it('surfaces failed Runtime conversion', async () => {
    vi.mocked(runPipelineInWorker).mockResolvedValue({ state: 'failed', errorMessage: 'incompatible graph' });
    await expect(convertWithCommunityEngine({ ...request(), engine: 'rvc-web-runtime', contentVec: {} as File, rmvpe: {} as File })).rejects.toThrow('incompatible graph');
  });
});
