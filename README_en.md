# Realtime Voice Changer Client (VCClient) v3

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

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
- 13 languages, light and dark themes

### Supported models

| Item | Support |
|---|---|
| RVC version | v2 (v1 is not supported) |
| F0 (pitch) | with / without |
| Sample rate | 32 kHz / 40 kHz / 48 kHz |
| Feature extractor | the official RVC `hubert_base` (ContentVec) |
| Pitch estimator | RMVPE |
| Index | faiss IVF Flat (the `.index` file RVC writes) |

Models trained with another feature extractor, such as a Japanese HuBERT, cannot be used.

### Platforms and backends

| OS | Backends | Requirements |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML needs a Direct3D 12 GPU (any vendor) |
| macOS 14 or later | Metal | Apple silicon |
| Linux (x86-64) | CPU, TensorRT | AVX2, glibc 2.39 or later, ALSA. TensorRT needs an NVIDIA GPU and driver |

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

Both versions also download the shared models needed for conversion on the first start (about 360 MB for v3).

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

- Windows: if SmartScreen shows a warning, choose "More info" → "Run anyway".
- macOS: the first time, right-click `VCClient.app` → "Open". If it still does not open, run
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. First start

The shared models needed for conversion (HuBERT and RMVPE, about 360 MB in total) are downloaded from Hugging Face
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
| Chunk length | The length converted at a time. Shorter means less delay and more load |
| Context length | How much preceding audio the conversion looks at. Longer is more stable and costs more |

Per-model settings are saved to the selected model when you change them. Conversion keeps up without dropouts
when the processing time in "Performance" stays below the chunk length.

### Using a GPU

Choose the backend in "More options" → "Advanced settings". Only the backends that the download supports are listed.

- **Windows (DirectML)** and **macOS (Metal)** need no extra setup.
- **Linux (TensorRT)** needs the NVIDIA driver and the NVIDIA TensorRT-RTX and CUDA runtime libraries, which are
  not included in the download. Press the download button in the backend section of "Advanced settings" to get them
  from NVIDIA's distribution and store them in the data folder (about 90 MB to download, about 210 MB on disk).
  Downloading them means that you accept NVIDIA's licenses; links to the licenses are next to the button.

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
| `src/engines/rvc` | Inference engine (C++): CPU (AVX2 / NEON), DirectML, TensorRT, Metal |
| `src/crates/rvcn` | Rust wrapper of the engine |
| `src/apps/server-core` | Model store, settings, audio routing, conversion thread |
| `src/apps/vcclient-server` | REST + WebSocket server |
| `src/apps/gui` | Screen (TypeScript + React) and window (Tauri) |

Build instructions are in the README of each folder.

## License

This software is released under the MIT License ([LICENSE](LICENSE)). The licenses of the bundled software are
shown in "More options" → "Licenses" on the screen and in `THIRD-PARTY-LICENSES.txt` of the download.

Each voice model has terms of use set by its author. Follow them when you use a model and when you publish
converted audio. Do not use another person's voice without their consent to impersonate them or to mislead people.

## Support

If you would like to support development: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).
