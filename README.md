# KageVox — Unified AI VTuber & Neural Voice Changer Studio

> **Project Merge Notice:** **KageVox** merges [**EasyVtuber**](https://github.com/NimuthuGanegoda/EasyVtuber) (real-time 3D VRM, Studio 2D, PNGTuber, MediaPipe face tracking, OBS Pop-Out, and the THA4/ONNX desktop client) with [**VoiceChanger (VC Client)**](https://github.com/w-okada/voice-changer) (in-browser ONNX neural RVC, AudioWorklet live DSP, and the local PyTorch/ONNX RVC/SVC/MMVC server) into **one unified repository and studio**.

**Live Web Studio (Zero Install):** [https://nimuthuganegoda.github.io/kagevox/](https://nimuthuganegoda.github.io/kagevox/)
**Developer Guide:** [README_dev.md](README_dev.md) · **Desktop VTuber Guide:** [desktop/README.md](desktop/README.md)

---

## Why KageVox?

Running a live VTuber avatar and an AI voice changer used to mean juggling two separate apps, duplicate microphone captures, mismatched character setups, and tangled OBS audio/video routing. **KageVox** fuses both projects into a single studio with deep integration:

- **Paired Anime Personas (3D VRM Avatar + Voice Sync):** Switching a persona updates your **real 3D rigged VRM VTuber model** (live blinking, eye gaze, MediaPipe + Kalidokit 3D head/neck/spine tracking, SpringBone hair physics, emotions, and real-time hair/eye/outfit cosplay styling — plus optional 2.5D portraits) **and** your **Voice Changer preset** (custom Live DSP AudioWorklet profile, verified Hugging Face Neural ONNX model, and exact Local AI Server RVC checkpoint) in one click. Toggle **Voice Linked** off anytime to mix and match freely.
- **Converted-Voice Lip-Sync & HD Recording:** Your converted voice output (Live AudioWorklet DSP, Browser Neural ONNX playback, or Local AI Server Bridge) automatically drives the 3D VTuber's viseme lip-sync (`aa`/`ih`/`ou`/`ee`/`oh`) across **all three avatar renderers** (`VRM 3D`, `2.5D Art`, and `Vector`) and muxes directly into `1024×1024` `.webm` stage recordings—with zero double-microphone contention.
- **Unified Web Studio (`web/` -> `docs/`):**
  - **Studio View:** Clean 3-zone obsidian studio with Left Rail (`Cast` / `Look` / `Stage` / `Setup`), Center `1024×1024` 3D VRM stage + zero-overflow bottom dock, and Right Rail Live Voice Changer Rack with real-time Dry/Wet Oscilloscope and 1-click **Test** voice preview.
  - **Voice Lab View:** Full-width Voice Changer rack (17 Live DSP presets including all 9 anime profiles, 9 verified zero-install Hugging Face Neural ONNX RVC v2 models, local AI Server Bridge, Soundboard, RVC `.zip` slot installer, and server-to-browser `.onnx` export) paired with a live floating **Mini Avatar PiP**.
  - **OBS Ready:** Frameless **Pop-Out OBS Stage** (`KageVox — OBS Stage`), clean Browser Source URLs (`?clean=1&bg=green&avatar=yae-miko`), Chroma Key backdrops, 11 built-in CC0/VRoid 3D `.vrm` rigs, drag-and-drop `.vrm`/`.png` loading, and unified Avatar+Voice Scene Profiles.
- **Unified Desktop & Local GPU Suite (`server/` + `desktop/`):**
  - **Local AI Voice Server (`server/`):** Full PyTorch/ONNX/DirectML/CUDA real-time voice conversion (RVC v1/v2, MMVC, so-vits-svc, DDSP-SVC, Beatrice, LLVC) on `http://127.0.0.1:18888`, now also serving the unified **KageVox Web Studio directly at `http://127.0.0.1:18888/studio/`** (zero CORS flags required!).
  - **EasyVtuber Desktop Engine (`desktop/`):** Local Talking Head Anime 3/4 + `ezvtuber-rt` (TensorRT / ONNX DirectML / OpenVINO / CUDA) with wxPython Studio Launcher GUI, VMC/iFacialMocap/OpenSeeFace/Webcam tracking, OBS Virtual Camera, Spout2, and MJPEG Live Receiver (`http://127.0.0.1:8000/`).

---

## Model Hub — Fetch 3D Avatar Models & Neural Voice Models

KageVox ships a one-stop **Model Hub** (left rail → **Models**) that downloads both
halves of a stream-ready stack — rigged 3D avatars and neural voice models — with
licences and credits attached to every entry.

| Family | What you get | Targets |
| :--- | :--- | :--- |
| **3D Avatar Models** (`.vrm`) | 11 VRoid Studio / VRM 1.0 stream rigs (Sendagaya Shino & Shibu, Victoria Rubin, Vivi, Vita, Darkness Shibu, Sakurada Fumiriya, VRoid samples A/B/C, Seed-san). One click **Wear** swaps the live Three.js rig. | In-browser (Cache API) |
| **Browser Neural Voices** (ONNX) | 9 RVC v2 voices that run fully offline in `onnxruntime-web` (Tokina Shigure, Tsukuyomi-chan, Kikoto Kurage, Kikoto Mahiro, Amitaro, JVNV F1/F2/M1/M2). | In-browser (Cache API) |
| **Server RVC Voices** (`.zip` / `.pth` + `.index`) | 9 anime-character packs **plus Hololive-class talent voices** (Gawr Gura, Ceres Fauna) installed straight into the local Python AI server. | Local AI server |
| **Neural TTS** (Piper) | 3 Piper voices (en_US `hfc_female`, `lessac`; en_GB `jenny_dioco`) with their JSON phoneme configs. | In-browser |
| **Helper graphs** | ContentVec feature extractor + CREPE-tiny pitch tracker used by the in-browser RVC pipeline. | In-browser |

Every row shows its size, sample rate, recommended pitch shift, licence, credit,
and a live link-health check. The **Voice Models** tab adds search, category
chips (Hololive-class / anime RVC / official character / TTS / helper) and a
Hololive-only toggle.

### Fetch from the command line (no browser)

`scripts/fetch_models.mjs` reads the *same* catalog (`web/src/studio/modelCatalog.ts`)
so the CLI and the UI can never drift apart.

```bash
# See everything in the catalog (id · kind · size · name)
node scripts/fetch_models.mjs --list

| Persona | Series | Default 3D VRM Rig | Live DSP Voice | Browser Neural ONNX (HF) | Local Server RVC |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Yae Miko** | Genshin Impact | `Sendagaya Shino` (3D VRM + Fox Ears) | `+4.5 st` | `TokinaShigure_o` (40 kHz) | `YaeMiko_RVC` |
| **Makima** | Chainsaw Man | `Sendagaya Shino` (3D VRM) | `+3.0 st` | `JVNV_F2_o` (40 kHz) | `Makima_RVC` |
| **Power** | Chainsaw Man | `Sendagaya Shino` (3D VRM + Horns) | `+6.0 st` | `KikotoMahiro_o` (40 kHz) | `Power_RVC` |
| **Hinata Hyuga** | Naruto | `Sendagaya Shino` (3D VRM) | `+5.0 st` | `Tsukuyomi-chan_o` (40 kHz) | `HinataHyuga_RVC` |
| **Mikasa Ackerman** | Attack on Titan | `Sendagaya Shibu` (3D Bob VRM) | `+2.5 st` | `TokinaShigure_o` (40 kHz) | `MikasaAckerman_RVC` |
| **Misa Amane** | Death Note | `Victoria Rubin` (3D Idol VRM) | `+6.5 st` | `Amitaro_o` (40 kHz) | `MisaAmane_RVC` |
| **Raiden Shogun** | Genshin Impact | `Sendagaya Shino` (3D VRM) | `+2.0 st` | `JVNV_F2_o` (40 kHz) | `RaidenShogun_RVC` |
| **Zenin Maki** | Jujutsu Kaisen | `Victoria Rubin` (3D VRM + Glasses) | `+3.5 st` | `KikotoMahiro_o` (40 kHz) | `ZeninMaki_RVC` |
| **Gojo Satoru** | Jujutsu Kaisen | `VRoid Sample C` (3D Male VRM) | `-1.5 st` | `JVNV_M1_o` (40 kHz) | `GojoSatoru_RVC` |

Plus **11 built-in CC0 / VRoid / VRM 1.0 3D avatar rigs**, **5 KageVox Studio Originals** (`Sakura`, `Kitsune`, `Neko`, `Cyber`, `Midnight`), and full custom `.vrm`, `.png/.webp`, `.onnx`, and RVC `.zip/.pth` support.

---

## Repository Layout

| Directory / File | Role |
| :--- | :--- |
| `web/` -> `docs/` | Unified **KageVox Web Studio** (React 19, Vite 8, TypeScript, Three.js/`three-vrm`, MediaPipe, `onnxruntime-web`, AudioWorklet DSP) built into `docs/` for GitHub Pages and `/studio/` |
| `server/` | **VoiceChanger (VC Client)** Python FastAPI + Socket.IO AI voice server (`MMVCServerSIO.py`, RVC/SVC/MMVC/DDSP-SVC/Beatrice, Soundboard, Presets, ONNX exporter) |
| `desktop/` | **EasyVtuber Desktop** Python backend, wxPython Studio Launcher (`desktop/gui/launcher2.py`), `ezvtuber-rt` TensorRT/ONNX runtime, anime portrait pack, and MJPEG receiver (`desktop/index.html`) |
| `client/` | Classic VC Client React/Webpack frontend (still served at `/` on the local voice server) |
| `extension/` | Chrome unpacked virtual microphone extension (`VCClient Virtual Mic`) |
| `start_kagevox.sh` / `start_kagevox.bat` | **Unified KageVox Launchers** (`--both`, `--voice`, `--vtuber`, `--vtuber-web`) |
| `start_local.sh` / `start_local.bat` / `install_windows.bat` | Voice server launchers & Windows zero-Python bootstrapper |
| `setup_virtual_mic_linux.sh` / `setup_virtual_mic_windows.ps1` | One-command Linux PipeWire/PulseAudio & Windows VB-Cable virtual mic setup |
| `scripts/fetch_models.mjs` / `models/` | Catalog-driven CLI downloader for VRM avatars + voice models (writes to git-ignored `models/`) |
| `VoiceChanger.spec` / `installer/VoiceChanger.nsi` | PyInstaller Windows EXE & NSIS installer specs |

---

## Quickstart

### Option 1 — Instant Browser Studio (Zero Install)
Open **[https://nimuthuganegoda.github.io/kagevox/](https://nimuthuganegoda.github.io/kagevox/)**:
- Face tracking (`MediaPipe`), 3D VRM / Studio 2D / PNGTuber rendering, live AudioWorklet DSP voice changing, and client-side Neural ONNX RVC all run **100% locally in your browser**.

### Option 2 — Unified Local Desktop + GPU AI Suite

#### Linux / macOS
```bash
# 1. Voice Changer AI Server environment (Python 3.10+ recommended)
python3 -m venv venv
source venv/bin/activate
pip install -r server/requirements.txt

# 2. (Optional) EasyVtuber Desktop THA4/ONNX backend
(cd desktop && bash install_reqs.sh)

# 3. Launch unified KageVox Studio (Voice Server :18888 + /studio/ + Desktop VTuber :8000)
bash start_kagevox.sh
```
Open **`http://127.0.0.1:18888/studio/`** for the unified KageVox Web Studio (same-origin local AI server access!), or **`http://127.0.0.1:18888/`** for the classic VC Client UI.

Launcher modes:
- `bash start_kagevox.sh --both` — Start Voice Server + EasyVtuber Desktop Web Output (default)
- `bash start_kagevox.sh --voice` — Start only the VoiceChanger AI Server
- `bash start_kagevox.sh --vtuber` — Launch EasyVtuber Desktop wxPython GUI
- `bash start_kagevox.sh --vtuber-web` — Start only EasyVtuber Desktop MJPEG feed (`:8000`)

#### Windows
- **Zero-Python Install:** Run `install_windows.bat` (auto-installs Python 3.10 + `venv`), optionally run `desktop\install_reqs.bat`, then run **`start_kagevox.bat`**.
- **Prebuilt Releases:** Download `VoiceChangerSetup.exe` / `VoiceChanger.exe` (bundles Python + `/studio/` UI) and `KageVoxVtuberClient.exe` (EasyVtuber Desktop GUI/backend) from [GitHub Releases](https://github.com/NimuthuGanegoda/kagevox/releases).

### Option 3 — Developing the Unified Web Studio
```bash
cd web
npm install
npm run dev          # Hot-reload dev server
npm run typecheck    # Strict TypeScript checks
npm run lint         # ESLint
npm test             # Vitest (70+ unit tests across VTuber + Voice + Personas)
npm run build        # Rebuilds production bundle into ../docs/
```

---

## Using KageVox with OBS Studio & Discord

### Video (VTuber Avatar -> OBS / Discord)
1. **OBS Pop-Out (Recommended):** Pick `Chroma Green` or `Chroma Blue` in the **Stage** tab, click **Pop-Out**, and add an OBS **Window Capture** targeting `KageVox — OBS Stage` with a Chroma Key filter.
2. **OBS Browser Source:** Open **OBS Guide** in the header to copy a clean URL such as `?clean=1&bg=transparent&avatar=yae-miko`.
3. **Discord / Zoom:** Click **Start Virtual Camera** in OBS Studio (or use EasyVtuber Desktop's `--output_virtual_cam` / Spout2 output).

### Audio (Converted Voice -> Discord / Games / OBS)
- **Browser apps (Discord Web, Google Meet) — no driver needed:** Load `extension/` via `chrome://extensions` ("Load unpacked"), start the local server, enable the extension on the tab, and pick **VCClient Virtual Mic**.
- **Windows desktop apps (Discord, OBS, games):** Run `setup_virtual_mic_windows.ps1` (Admin) to install [VB-Cable](https://vb-audio.com/Cable/), set VC output to **CABLE Input**, and pick **CABLE Output** as your microphone.
- **Linux (PipeWire / PulseAudio):** Run `bash setup_virtual_mic_linux.sh` (add `--autostart` for systemd persistence) to create `VoiceChangerMic` (`VoiceChangerMic.monitor`).

---

## Low-Spec / Older Hardware Preset (Local AI Voice Server)

| Setting | Value | Why |
| :--- | :--- | :--- |
| CHUNK | `192–256` | Lower latency; raise if crackling occurs |
| EXTRA | `2048` | Halves per-chunk compute vs 4096 |
| F0 Det. | `rmvpe_onnx` or `fcpe` | Fastest accurate pitch extractors |
| GPU | Your GPU if listed, else `-1` (CPU) | DirectML covers AMD/Intel/NVIDIA on Windows; CUDA used automatically on NVIDIA |
| SilenceFront | `on` | Skips compute on lookahead silence |
| Model | ONNX (use `Export -> Browser .onnx` or upload `.onnx`) | Faster on CPU & DirectML and runnable directly in-browser |

---

## Docker & Legacy Server Notes

- To run the voice server in Docker, see [docker_vcclient/README_en.md](docker_vcclient/README_en.md) and [README_dev.md](README_dev.md).
- Supported local AI Voice Conversion engines: [RVC](https://github.com/liujing04/Retrieval-based-Voice-Conversion-WebUI), [MMVC](https://github.com/isletennos/MMVC_Trainer), [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc), [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC), and [Beatrice](https://prj-beatrice.com/) (non-MIT; see `server/voice_changer/Beatrice/`).
- Local server conveniences: `GET /api/health` public health probe, `/studio/` unified KageVox Web Studio mount, `/` classic VC Client UI, Soundboard upload/play/stop, local OS TTS, and saved server presets.

---

## Acknowledgments

KageVox stands on the shoulders of two remarkable open-source ecosystems:

- **Voice Changer Ecosystem:**
  - [w-okada/voice-changer (VC Client)](https://github.com/w-okada/voice-changer) — Real-time AI Voice Conversion foundation
  - [Tsukuyomi-chan Corpus (CV. Yumesaki Rei)](https://tyc.rei-yumesaki.net/material/corpus/) (`Copyright. Rei Yumesaki`)
  - [Amitaro's Onsozai kobo](https://amitaro.net/)
  - [Replica doll (Kikoto Mahiro / Kikoto Kurage)](https://kikyohiroto1227.wixsite.com/kikoto-utau)
  - Community RVC v2 anime model creators (`Kuma6`, `Tsuinzues`, `Tre2003`, `gorogorogorochan`, `Kamsaka`, `liilliliiiliil`, `mikasa3939`)
- **EasyVtuber Ecosystem:**
  - [EasyVtuber](https://github.com/NimuthuGanegoda/EasyVtuber) — Unified Web + Desktop VTuber Studio
  - [Pramook Khungurn — Talking Head Anime 3/4](https://github.com/pkhungurn/talking-head-anime-4-demo)
  - [zpeng11/ezvtuber-rt](https://github.com/zpeng11/ezvtuber-rt) — TensorRT / ONNX VTuber inference runtime
  - [GunwooHan](https://github.com/GunwooHan) — Desktop launcher architecture
  - [Google MediaPipe FaceLandmarker](https://github.com/google-ai-edge/mediapipe), [Pixiv `@pixiv/three-vrm`](https://github.com/pixiv/three-vrm), and [Kalidokit](https://github.com/yeemachine/kalidokit)

## Terms of Use

In accordance with the Tsukuyomi-chan Corpus Terms of Use, converted voices from Tsukuyomi-chan must not be used for criticizing/attacking individuals, advocating/opposing specific political positions/religions/ideologies, unzoned strongly stimulating expressions, or publicly redistributing secondary voice materials. See also the terms of use for [Amitaro's koe-sozai kobo](https://amitaro.net/voice/faq/#index_id6) and [Replica doll (Kikoto Mahiro)](https://kikyohiroto1227.wixsite.com/kikoto-utau/ter%EF%BD%8Ds-of-service).

## Disclaimer

We are not liable for any direct, indirect, consequential, incidental, or special damages arising out of or in any way connected with the use or inability to use this software.
