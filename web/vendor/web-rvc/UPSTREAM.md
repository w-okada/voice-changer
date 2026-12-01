# Web RVC engine

Source: https://github.com/ouor/rvc-webgpu
Revision: fdb401db52fef879470d1f502fc1235129e0fd41
License: MIT (see LICENSE).

Only the engine, model IO, DSP, formats, shared types and worker client are vendored.
The worker URL in app/engine-client.ts uses .js for the separately compiled output.
An extra blank line at the end of engine/rvc/net.ts is removed.
`npm run build:engines` generates dist/ with upstream's strict TypeScript settings.
Generated dist/ is not committed. Vite bundles its worker and dependencies locally.
Upstream tests are not included in this source subset. KageVox tests its adapter separately.
No model weights are included. Model licenses are separate from this code license.
