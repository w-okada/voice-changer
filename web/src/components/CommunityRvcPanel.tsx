import { useEffect, useRef, useState } from 'react';
import { convertWithCommunityEngine, WEB_RVC_MODELS, type CommunityEngine } from '../audio/communityRvc';
import { BROWSER_ONNX_MODELS, fetchCachedModelBuffer } from '../audio/onnxRvcEngine';
import { extractMonoFloat32 } from '../audio/voiceEngine';

/** Independent clip workflow: community engines do not contend with live microphone capture. */
export function CommunityRvcPanel() {
  const [engine, setEngine] = useState<CommunityEngine>('web-rvc');
  const [model, setModel] = useState<File>();
  const [audio, setAudio] = useState<File>();
  const [contentVec, setContentVec] = useState<File>();
  const [rmvpe, setRmvpe] = useState<File>();
  const [index, setIndex] = useState<File>();
  const [modelSampleRate, setModelSampleRate] = useState<32000 | 40000 | 48000>(40000);
  const [catalogId, setCatalogId] = useState('');
  const [pitch, setPitch] = useState(0);
  const [base, setBase] = useState(WEB_RVC_MODELS);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('Choose a voice model and a recording. Processing stays on this device.');
  const [error, setError] = useState('');
  const [result, setResult] = useState('');
  const resultRef = useRef('');
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (resultRef.current) URL.revokeObjectURL(resultRef.current);
    };
  }, []);

  const convert = async () => {
    if ((!model && !catalogId) || !audio || busy) return;
    setBusy(true); setError('');
    try {
      let voiceModel = model;
      if (catalogId) {
        const entry = BROWSER_ONNX_MODELS.find(m => m.id === catalogId)!;
        setStatus(`Downloading ${entry.name}…`);
        voiceModel = new File([await fetchCachedModelBuffer(entry.modelUrls ?? entry.modelUrl)], `${entry.id}.onnx`);
      }
      const ctx = new AudioContext();
      let decoded: AudioBuffer;
      try { decoded = await ctx.decodeAudioData(await audio.arrayBuffer()); }
      finally { await ctx.close(); }
      const blob = await convertWithCommunityEngine({
        engine, model: voiceModel!, contentVec, rmvpe, index, pitch, modelSampleRate, modelBaseUrl: base,
        samples: extractMonoFloat32(decoded), sampleRate: decoded.sampleRate,
        onProgress: message => { if (mounted.current) setStatus(message); },
      });
      if (!mounted.current) return;
      if (resultRef.current) URL.revokeObjectURL(resultRef.current);
      resultRef.current = URL.createObjectURL(blob);
      setResult(resultRef.current);
      setStatus('Conversion complete. Play or download your converted voice.');
    } catch (e) {
      if (mounted.current) setError(e instanceof Error ? e.message : String(e));
    } finally { if (mounted.current) setBusy(false); }
  };

  return <details className="kv-card">
    <summary>Community voice engines · convert a recording</summary>
    <p>Use Web RVC or RVC Web Runtime without a Python server. First-run model downloads can be large. This converts clips; live mic uses the controls above.</p>
    <fieldset disabled={busy}>
      <label>Voice engine <select value={engine} onChange={e => setEngine(e.target.value as CommunityEngine)}>
        <option value="web-rvc">Web RVC · automatic WebGPU / CPU</option>
        <option value="rvc-web-runtime">RVC Web Runtime · CPU compatibility engine</option>
      </select></label>
      <p><label>Catalog voice <select value={catalogId} onChange={e => { setCatalogId(e.target.value); const m = BROWSER_ONNX_MODELS.find(m => m.id === e.target.value); if (m) setModelSampleRate(m.sampleRate as 32000 | 40000 | 48000); }}><option value="">Use uploaded voice model</option>{BROWSER_ONNX_MODELS.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select></label></p>
      <p><label>ONNX voice sample rate <select value={modelSampleRate} onChange={e => setModelSampleRate(Number(e.target.value) as 32000 | 40000 | 48000)}>{[32000, 40000, 48000].map(sr => <option key={sr} value={sr}>{sr} Hz</option>)}</select></label></p>
      <p><label>Voice model <input type="file" accept={engine === 'web-rvc' ? '.pth,.onnx,.zip' : '.pth,.onnx'} onChange={e => setModel(e.target.files?.[0])} /></label></p>
      <p><label>Voice recording <input type="file" accept="audio/*" onChange={e => setAudio(e.target.files?.[0])} /></label></p>
      <p><label>Optional retrieval index <input type="file" accept=".index" onChange={e => setIndex(e.target.files?.[0])} /></label></p>
      <p><label>Pitch (semitones) <input type="number" min={-24} max={24} value={pitch} onChange={e => setPitch(Number(e.target.value))} /></label></p>
      {engine === 'web-rvc' ? <p><label>Shared model host <input type="url" value={base} onChange={e => setBase(e.target.value)} /></label><br />Use the published host or a custom HTTPS folder containing Web RVC’s registry.json and models.</p> : <>
        <p><label>ContentVec ONNX <input type="file" accept=".onnx" onChange={e => setContentVec(e.target.files?.[0])} /></label></p>
        <p><label>RMVPE ONNX <input type="file" accept=".onnx" onChange={e => setRmvpe(e.target.files?.[0])} /></label></p>
        <p>RVC Web Runtime currently supports RVC v2 voices. Use helper graphs compatible with that project.</p>
      </>}
      <button className="kv-btn primary" type="button" disabled={(!model && !catalogId) || !audio || (engine === 'rvc-web-runtime' && (!contentVec || !rmvpe))} onClick={() => void convert()}>
        {busy ? 'Converting…' : 'Convert recording'}
      </button>
    </fieldset>
    <p role="status">{status}</p>
    {error && <p role="alert">{error}</p>}
    {result && <><audio controls src={result} /><p><a href={result} download="kagevox-community-voice.wav">Download converted WAV</a></p></>}
    <p><a href="https://github.com/ouor/rvc-webgpu" target="_blank" rel="noreferrer">Web RVC</a> · <a href="https://github.com/moyue23/rvc-web-runtime" target="_blank" rel="noreferrer">RVC Web Runtime</a></p>
  </details>;
}
