# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

A real-time voice changer that uses AI. It runs on its own inference engine without Python or PyTorch, and
each download is about 10 MB. It works on a CPU alone, and a GPU gives lower latency.

v3 is a rewrite. It is not compatible with the settings, data or API of v2 and earlier.

## Features

- Convert your microphone in real time and send the result to speakers or a virtual audio device
- Register several voice models and switch between them (pitch and other settings are saved per model)
- Index search (moves the timbre toward the training data) and protection of unvoiced sounds
- Use it from a browser on another PC or a phone (converts with that browser's microphone and speakers)
- Control it from other applications through a REST and WebSocket API
- Download sample voice models from the screen
- 14 languages, light and dark themes

### Supported models

| Item | Support |
|---|---|
| RVC version | v2 (v1 is not supported) |
| F0 (pitch) | with / without |
| Sample rate | 32 kHz / 40 kHz / 48 kHz |
| Feature extractor | the official RVC `hubert_base` (ContentVec) |
| Pitch estimator | AstraF0 (default), RMVPE |
| Index | faiss IVF Flat (the `.index` file RVC writes) |

Models trained with Applio using the Chinese, Japanese or Korean HuBERT, SPIN or SPIN v2 as the feature extractor can also be used (the file they need, about 360 MB, is downloaded when you select such a model). Applio's RefineGAN models (24 kHz / 32 kHz) can be used as well.

### Platforms and backends

| OS | Backends | Requirements |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML needs a Direct3D 12 GPU (any vendor) |
| macOS 14 or later | Metal | Apple silicon |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 or later, ALSA. TensorRT needs an NVIDIA GPU and driver. ROCm needs an AMD GPU and ROCm (experimental) |

The window needs the WebView2 runtime on Windows (included in Windows 11) and WebKitGTK 4.1 on Linux.
Neither is needed when you start only the server and use a browser.

## Conversion speed (compared with v1)

Time for one conversion (80 ms chunks, RMVPE for F0, no index). Figures are medians, with the 99th percentile in parentheses.
Both versions ran on the same machine with the same model (v2, 40 kHz, with F0). v1 is the last 1.5.3 release.

![Conversion time of v1 and v3](src/docs/speed-v1-v3.en.svg)

| Machine | Configuration | v1 | v3 | Speed-up |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (pinned to 4 cores) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

When the conversion time exceeds the chunk length (80 ms here), conversion cannot keep up with real time. v1 on the CPU and on the Mac
exceeds 80 ms.

This is the time to process one chunk (it includes HuBERT feature extraction, F0 extraction, synthesis, crossfading and sample-rate
conversion). It is not the delay before you hear the converted voice (the latency). The latency is this time plus the following.

- Waiting for a chunk to fill: 0 to the chunk length (0 to 80 ms here; the first samples of a chunk wait the longest)
- Holding back the tail of the output, which is not final until it is crossfaded with the next chunk: the crossfade plus SOLA length
  (60 ms by default)
- The delay of sample-rate conversion (about 6 ms with 48 kHz input and output)
- The buffers of the audio devices and, over a network, the transmission time

- v1 ran from the distributed executables on Windows and Mac, and from source on Linux. On Windows, the v1 model was exported to ONNX
  with v1's own export function (the .pth as is runs on the CPU in 161.9 ms).
- The v1 time is the round trip of its HTTP conversion endpoint minus the round trip without conversion. The v3 time is measured by the
  server itself.
- Each condition was measured once for 30 seconds. On Linux, v3 with TensorRT fp32 takes 21.1 ms (21.8).
- Times depend on the machine, the model and the settings.

### Download size

Size of the file you download. For v1, these are the packages used in the measurement above.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (no package; runs from source) | 8.4 MB |

Both versions also download the shared models needed for conversion on the first start (about 190 MB for v3).

## Usage

### 1. Download and start

Get the download for your OS from [Releases](https://github.com/w-okada/voice-changer/releases) and extract it.

| OS | With a window | Server only |
|---|---|---|
| Windows | double-click `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | double-click `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

When you start only the server, open `http://127.0.0.1:18888/` in a browser. If port 18888 is in use, the server
takes the next free port; the address is printed when it starts.

The application is not code-signed.

Because of this, your browser, Windows or antivirus software may show a warning when you download or start it,
and some antivirus products may flag it by mistake. The released files are built from the source in this repository by GitHub Actions.

- Windows: if SmartScreen shows a warning, choose "More info" → "Run anyway".
- macOS: the first time, right-click `VCClient.app` → "Open". If it still does not open, run
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. First start

The shared models needed for conversion (HuBERT and AstraF0, about 190 MB in total) are downloaded from Hugging Face and GitHub
on the first start. The progress is shown on the screen.

No voice model is included. Prepare one in either way:

- **Upload model**: register an RVC v2 `.pth` file. You can add an `.index` file and an icon image with it.
- **Get samples**: choose sample voice models to download. Each one has terms of use; read them before you use the voice.

### 3. Convert

1. Select a voice model by pressing its tile.
2. Choose the microphone and speakers in "Audio settings" of the "Input / output" card.
3. Press "Start".

| Setting | Meaning |
|---|---|
| Pitch shift | Raises or lowers the voice in semitones |
| Index ratio | How strongly the timbre moves toward the training data. 0 turns the search off |
| Protect | How strongly unvoiced sounds (consonants, breath) are kept from the search. 0.5 turns it off |
| Quality | Sets chunk length, context length and join search range together. Higher quality adds delay |
| Chunk length | The length converted at a time. Shorter means less delay and more load |
| Context length | How much preceding audio the conversion looks at. Longer is more stable and costs more |

Per-model settings are saved to the selected model when you change them. Conversion keeps up without dropouts
when the processing time in "Performance" stays below the chunk length.

### Using a GPU

Choose the backend in "More options" → "Advanced settings". Only the backends that the download supports are listed.

- **Windows (DirectML)** and **macOS (Metal)** need no extra setup.
- **DirectML on Windows 10** needs a newer `DirectML.dll` that you add yourself. The one that ships with Windows 10 is too old,
  and starting a conversion fails with `DMLCreateDevice1 failed`. Open [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) on NuGet, click
  "Download package", rename the downloaded `.nupkg` to `.zip`, extract it, and copy `bin\x64-win\DirectML.dll` into the folder
  that contains `vcclient-server.exe`. A Windows 11 that has not been updated for a long time also ships a `DirectML.dll` that is too old and needs the same steps (the error is `the DirectML.dll of this Windows is too old`; up to 3.0.2 it is `CreateOperator(DML type 157, …) failed`). An up-to-date Windows 11 does not need this.
- **Linux (TensorRT)** needs the NVIDIA driver and the NVIDIA TensorRT-RTX and CUDA runtime libraries, which are
  not included in the download. Press the download button in the backend section of "Advanced settings" to get them
  from NVIDIA's distribution and store them in the data folder (about 90 MB to download, about 210 MB on disk).
  Downloading them means that you accept NVIDIA's licenses; links to the licenses are next to the button.
  Also, the Linux download does not include the TensorRT plugin (`librvcn_trt.so`). Without it, TensorRT is not listed as a
  backend. To use TensorRT, build the plugin as described in [TensorRT plugin for Linux](#tensorrt-plugin-for-linux) and put it
  in the folder of the download.
- **Linux (ROCm, for AMD GPUs; experimental)** needs AMD's ROCm (the HIP runtime), which you install yourself. The library is
  looked up in the library search path, `$ROCM_PATH/lib` and `/opt/rocm/lib`, in this order, and rocm is listed as a backend when it is
  found. There is no per-model compilation, so it starts within seconds. It runs in fp32 regardless of the precision setting.
  It has only been tested on a Radeon RX 7900 XTX (Ubuntu 24.04 on WSL2, ROCm 10.0.0). In the same environment, ROCm 10.1 and 10.2
  hung while transferring data to the GPU.

Changing a setting rebuilds the engine for the GPU, which can take a few seconds.

### Using it from a browser on another device

Set the mode of the "Input / output" card to "Network" to convert with the microphone and speakers of the browser
that shows the screen. To open it from another device, start the server as follows and open
`https://<IP address of this PC>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

A browser needs HTTPS to use the microphone. The certificate is self-signed, so the browser shows a warning.
On a network you do not trust, add a passphrase with `--token`.

## Where data is stored

| OS | Location |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

It holds the models, settings, shared models, GPU caches and logs. Use `--data-dir` to change the location.
"More options" → "Data management" shows the usage and can reset the data.

## API

Everything the screen does is available through the REST API, and audio can be sent and received over WebSocket.

- REST / WebSocket reference: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- C API of the conversion engine (core API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Server options: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Layout

| Folder | Contents |
|---|---|
| `src/engines/rvc` | Inference engine (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Rust wrapper of the engine |
| `src/apps/server-core` | Model store, settings, audio routing, conversion thread |
| `src/apps/vcclient-server` | REST + WebSocket server |
| `src/apps/gui` | Screen (TypeScript + React) and window (Tauri) |

Build instructions are in the README of each folder.

## Building

The downloads are built with the scripts in `tools/package/`. The output goes to `dist-package/`.

| OS | Script | Where to build |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (cross-build with llvm-mingw) |
| macOS (Apple silicon) | `tools/package/package_macos.sh` | Mac |

The tools each script needs are listed at the top of the script.

GitHub Actions (`.github/workflows/build.yml`) builds the three downloads with the same scripts. Pushing a tag that starts with
`v` builds them and attaches them to a draft release. The workflow can also be started manually; it then only builds, and attaches
the downloads to a draft release only if you enter a release tag.

### TensorRT plugin for Linux

To use TensorRT on Linux, the plugin `librvcn_trt.so` must be in the same folder as `vcclient-server`. Building it needs NVIDIA's
SDK, so GitHub Actions does not build it. Build it as follows.

1. Prepare the following.
   - clang++ 18
   - The TensorRT for RTX 1.7.1 SDK (for CUDA 12.9). Get it from NVIDIA's developer site after accepting the license.
   - The CUDA 12.9 runtime archive (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), one of the redistributable archives
     that NVIDIA publishes.
2. Build.

   ```sh
   TENSORRT_RTX_ROOT=<where TensorRT-RTX-1.7.1.116 was extracted> \
   CUDA_PATH=<where the cuda_cudart archive was extracted> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<output folder> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Put `<output folder>/librvcn_trt.so` in the folder where you extracted the download (next to `vcclient-server`).

Running `tools/package/package_linux.sh` with the same `TENSORRT_RTX_ROOT` and `CUDA_PATH` produces a download that includes the
plugin (`VCCLIENT_SKIP_TRT=1` leaves the plugin out).

After the plugin is in place, get the NVIDIA libraries needed at run time from the screen, as described in
[Using a GPU](#using-a-gpu).

## License

This software is released under the MIT License ([LICENSE](LICENSE)). The licenses of the bundled software are
shown in "More options" → "Licenses" on the screen and in `THIRD-PARTY-LICENSES.txt` of the download.

Each voice model has terms of use set by its author. Follow them when you use a model and when you publish
converted audio. Do not use another person's voice without their consent to impersonate them or to mislead people.

## Support

If you would like to support development: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
