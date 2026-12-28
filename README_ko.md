# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

AI를 사용하는 실시간 보이스 체인저입니다. Python이나 PyTorch 없이 자체 추론 엔진으로 동작하며,
배포 파일은 10 MB 정도입니다. CPU만으로도 동작하고, GPU가 있으면 지연이 더 짧아집니다.

v3는 새로 작성한 버전입니다. v2 이전의 설정, 데이터, API와는 호환되지 않습니다.

## 기능

- 마이크 음성을 실시간으로 변환하여 스피커나 가상 오디오 장치로 출력
- 음성 모델을 여러 개 등록하고 전환 (피치 등의 설정은 모델별로 저장)
- 인덱스 검색 (음색을 학습 데이터에 가깝게 함) 및 무성음 보호
- 다른 PC나 스마트폰의 브라우저에서 사용 (해당 브라우저의 마이크와 스피커로 변환)
- REST 및 WebSocket API로 다른 애플리케이션에서 제어
- 샘플 음성 모델을 화면에서 내려받기
- 14개 언어, 라이트 / 다크 테마

### 지원하는 모델

| 항목 | 지원 |
|---|---|
| RVC 버전 | v2 (v1은 지원하지 않음) |
| F0 (피치) | 있음 / 없음 |
| 샘플링 레이트 | 32 kHz / 40 kHz / 48 kHz |
| 특징 추출기 | RVC 공식 `hubert_base` (ContentVec) |
| 피치 추정기 | AstraF0 (기본값), RMVPE |
| 인덱스 | faiss IVF Flat (RVC가 출력하는 `.index` 파일) |

Applio로 학습한 모델 중 특징 추출기로 중국어·일본어·한국어 HuBERT, SPIN, SPIN v2를 선택한 모델도 사용할 수 있습니다 (필요한 파일 약 360 MB는 해당 모델을 선택할 때 내려받습니다). Applio의 RefineGAN 모델 (24 kHz / 32 kHz)도 사용할 수 있습니다.

### 플랫폼과 백엔드

| OS | 백엔드 | 요구 사항 |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML은 Direct3D 12를 지원하는 GPU 필요 (제조사 무관) |
| macOS 14 이상 | Metal | Apple 실리콘 |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 이상, ALSA. TensorRT는 NVIDIA GPU와 드라이버 필요. ROCm은 AMD GPU와 ROCm 필요 (실험적) |

창을 표시하려면 Windows에서는 WebView2 런타임 (Windows 11에는 포함), Linux에서는 WebKitGTK 4.1이 필요합니다.
서버만 실행하고 브라우저로 사용하는 경우에는 둘 다 필요하지 않습니다.

## 변환 속도 (v1과 비교)

변환 1회 (청크 80 ms, F0는 RMVPE, 인덱스 없음)에 걸리는 시간입니다. 수치는 중앙값이며, 괄호 안은 99번째 백분위수입니다.
두 버전 모두 같은 기기에서 같은 모델 (v2, 40 kHz, F0 있음)로 측정했습니다. v1은 1.5.3 계열의 마지막 릴리스입니다.

![v1과 v3의 변환 시간](src/docs/speed-v1-v3.en.svg)

| 기기 | 구성 | v1 | v3 | 속도 향상 |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (4코어로 고정) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

변환 시간이 청크 길이 (여기서는 80 ms)를 넘으면 실시간으로 변환할 수 없습니다. v1은 CPU와 Mac에서
80 ms를 넘습니다.

이 시간은 청크 하나를 처리하는 데 걸리는 시간입니다 (HuBERT 특징 추출, F0 추출, 음성 합성, 크로스페이드, 샘플레이트 변환을 포함합니다).
변환된 목소리가 늦게 들리는 시간 (지연)이 아닙니다. 지연은 이 시간에 다음을 더한 길이입니다.

- 청크가 쌓이기를 기다리는 시간: 0에서 청크 길이까지 (여기서는 0에서 80 ms까지. 청크의 앞쪽 소리일수록 더 오래 기다립니다)
- 크로스페이드를 위해 아직 확정되지 않은 출력의 끝부분을 다음 청크까지 보류하는 시간: 크로스페이드 + SOLA 길이 (기본값 60 ms)
- 샘플레이트 변환의 지연 (48 kHz 입출력에서 약 6 ms)
- 오디오 장치의 버퍼와, 네트워크를 거칠 때는 통신 시간

- v1은 Windows와 Mac에서는 배포된 실행 파일로, Linux에서는 소스로 실행했습니다. Windows에서는 v1 모델을 v1 자체의 내보내기 기능으로
  ONNX로 내보냈습니다 (.pth 그대로는 CPU에서 161.9 ms).
- v1의 시간은 HTTP 변환 엔드포인트의 왕복 시간에서 변환하지 않을 때의 왕복 시간을 뺀 값입니다. v3의 시간은 서버가 직접
  측정한 값입니다.
- 각 조건은 30초 동안 1회 측정했습니다. Linux에서 v3는 TensorRT fp32일 때 21.1 ms (21.8)입니다.
- 시간은 기기, 모델, 설정에 따라 달라집니다.

### 다운로드 크기

내려받는 파일의 크기입니다. v1은 위 측정에 사용한 패키지입니다.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (패키지 없음. 소스로 실행) | 8.4 MB |

두 버전 모두 이와 별도로 변환에 필요한 공용 모델을 처음 실행할 때 내려받습니다 (v3는 약 190 MB).

## 사용 방법

### 1. 내려받아 실행하기

[Releases](https://github.com/w-okada/voice-changer/releases)에서 사용하는 OS에 맞는 파일을 내려받아 압축을 풉니다.

| OS | 창과 함께 실행 | 서버만 실행 |
|---|---|---|
| Windows | `vcclient-app.exe`를 더블 클릭 | `vcclient-server.exe` |
| macOS | `VCClient.app`을 더블 클릭 | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

서버만 실행한 경우에는 브라우저에서 `http://127.0.0.1:18888/`을 엽니다. 포트 18888이 사용 중이면 서버는
비어 있는 다음 포트를 사용합니다. 실제 주소는 시작할 때 표시됩니다.

이 애플리케이션은 코드 서명이 되어 있지 않습니다.

그래서 다운로드하거나 실행할 때 브라우저, Windows, 백신 소프트웨어가 경고를 표시할 수 있습니다.
일부 백신 소프트웨어가 잘못 탐지하는 경우도 있습니다. 배포 파일은 이 저장소의 소스를 GitHub Actions로 빌드한 것입니다.

- Windows: SmartScreen 경고가 표시되면 "추가 정보" → "실행"을 선택합니다.
- macOS: 처음에는 `VCClient.app`을 마우스 오른쪽 버튼으로 클릭 → "열기". 그래도 열리지 않으면
  `xattr -dr com.apple.quarantine VCClient.app`을 실행합니다.

### 2. 첫 실행

변환에 필요한 공용 모델 (HuBERT와 AstraF0, 합계 약 190 MB)을 처음 실행할 때 Hugging Face와 GitHub에서
내려받습니다. 진행 상황은 화면에 표시됩니다.

음성 모델은 포함되어 있지 않습니다. 다음 중 한 가지 방법으로 준비합니다.

- **모델 업로드**: RVC v2 `.pth` 파일을 등록합니다. `.index` 파일과 아이콘 이미지도 함께 등록할 수 있습니다.
- **샘플 받기**: 샘플 음성 모델을 골라 내려받습니다. 모델마다 이용 약관이 있으니 음성을 사용하기 전에 꼭 읽어 주세요.

### 3. 변환하기

1. 음성 모델의 타일을 눌러 모델을 선택합니다.
2. "입력 / 출력" 카드의 "오디오 설정"에서 마이크와 스피커를 선택합니다.
3. "시작"을 누릅니다.

| 설정 | 의미 |
|---|---|
| 피치 시프트 | 목소리 높이를 반음 단위로 올리거나 내립니다 |
| 인덱스 비율 | 음색을 학습 데이터에 가깝게 하는 강도. 0이면 검색을 사용하지 않습니다 |
| 프로텍트 | 무성음 (자음, 숨소리)을 검색의 영향에서 보호하는 강도. 0.5이면 꺼집니다 |
| 품질 | 청크 길이, 컨텍스트 길이, 이음매 탐색 범위를 한꺼번에 설정합니다. 품질을 높이면 지연이 늘어납니다 |
| 청크 길이 | 한 번에 변환하는 길이. 짧을수록 지연이 줄고 부하가 커집니다 |
| 컨텍스트 길이 | 변환할 때 참조하는 앞쪽 오디오의 길이. 길수록 안정적이고 부하가 커집니다 |

모델별 설정은 변경하면 선택한 모델에 저장됩니다. "성능"의 처리 시간이 청크 길이보다 짧게 유지되면
끊김 없이 변환됩니다.

### GPU 사용하기

"추가 옵션" → "고급 설정"에서 백엔드를 선택합니다. 해당 배포 파일이 지원하는 백엔드만 표시됩니다.

- **Windows (DirectML)** 와 **macOS (Metal)** 는 추가 준비가 필요 없습니다.
- **Windows 10에서 DirectML을 사용**하려면 새 `DirectML.dll`을 직접 넣어야 합니다. Windows 10에 포함된 것은 오래되어,
  그대로는 변환을 시작할 때 `DMLCreateDevice1 failed` 오류가 납니다. NuGet의 [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML)에서
  "Download package"를 누르고, 받은 `.nupkg`의 확장자를 `.zip`으로 바꿔 압축을 푼 다음, 안에 있는 `bin\x64-win\DirectML.dll`을
  `vcclient-server.exe`와 같은 폴더에 넣으십시오. Windows 11도 오랫동안 업데이트하지 않았다면 포함된 `DirectML.dll`이 오래되어 같은 절차가 필요합니다(오류는 `the DirectML.dll of this Windows is too old`, 3.0.2까지는 `CreateOperator(DML type 157, …) failed`). 업데이트된 Windows 11에서는 필요 없습니다.
- **Linux (TensorRT)** 는 NVIDIA 드라이버와 NVIDIA TensorRT-RTX 및 CUDA 런타임 라이브러리가 필요하며, 이들은
  배포 파일에 포함되어 있지 않습니다. "고급 설정"의 백엔드 항목에 있는 내려받기 버튼을 누르면 NVIDIA 배포처에서
  내려받아 데이터 폴더에 저장합니다 (다운로드 약 90 MB, 디스크에서 약 210 MB).
  내려받으면 NVIDIA 라이선스에 동의한 것으로 간주됩니다. 라이선스 링크는 버튼 옆에 있습니다.
  또한 Linux용 배포 파일에는 TensorRT 플러그인 (`librvcn_trt.so`)이 포함되어 있지 않습니다. 플러그인이 없으면 백엔드에
  TensorRT가 표시되지 않습니다. TensorRT를 사용하려면 [Linux용 TensorRT 플러그인](#linux용-tensorrt-플러그인)의 절차대로
  플러그인을 빌드하여 배포 파일의 폴더에 넣으세요.
- **Linux (ROCm, AMD GPU용. 실험적)** 는 AMD의 ROCm (HIP 런타임)을 직접 설치해야 합니다. 라이브러리 검색 경로,
  `$ROCM_PATH/lib`, `/opt/rocm/lib` 순서로 찾으며, 발견되면 백엔드에 rocm이 표시됩니다. 모델별 컴파일이 없어 몇 초 만에 시작됩니다.
  정밀도 설정과 관계없이 fp32로 동작합니다.
  동작을 확인한 것은 Radeon RX 7900 XTX (WSL2의 Ubuntu 24.04, ROCm 10.0.0)뿐입니다. 같은 환경의 ROCm 10.1 / 10.2에서는 GPU로 전송하는 중에 멈췄습니다.

설정을 변경하면 GPU용 엔진을 다시 빌드하므로 몇 초가 걸릴 수 있습니다.

### 다른 기기의 브라우저에서 사용하기

"입력 / 출력" 카드의 모드를 "네트워크"로 설정하면 화면을 표시하는 브라우저의 마이크와 스피커로
변환합니다. 다른 기기에서 열려면 서버를 다음과 같이 실행하고
`https://<이 PC의 IP 주소>:18888/`을 엽니다.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

브라우저에서 마이크를 사용하려면 HTTPS가 필요합니다. 인증서는 자체 서명된 것이므로 브라우저에 경고가 표시됩니다.
신뢰할 수 없는 네트워크에서는 `--token`으로 암호를 설정하세요.

## 데이터 저장 위치

| OS | 위치 |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

모델, 설정, 공용 모델, GPU 캐시, 로그가 저장됩니다. `--data-dir`로 위치를 변경할 수 있습니다.
"추가 옵션" → "데이터 관리"에서 사용량을 확인하고 데이터를 초기화할 수 있습니다.

## API

화면에서 하는 모든 작업은 REST API로도 할 수 있으며, 오디오는 WebSocket으로 송수신할 수 있습니다.

- REST / WebSocket 레퍼런스: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- 변환 엔진의 C API (코어 API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- 서버 옵션: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## 구성

| 폴더 | 내용 |
|---|---|
| `src/engines/rvc` | 추론 엔진 (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | 엔진의 Rust 래퍼 |
| `src/apps/server-core` | 모델 저장소, 설정, 오디오 라우팅, 변환 스레드 |
| `src/apps/vcclient-server` | REST + WebSocket 서버 |
| `src/apps/gui` | 화면 (TypeScript + React)과 창 (Tauri) |

빌드 방법은 각 폴더의 README에 있습니다.

## 빌드

배포 파일은 `tools/package/`의 스크립트로 빌드합니다. 출력 위치는 `dist-package/`입니다.

| OS | 스크립트 | 빌드하는 곳 |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (llvm-mingw로 크로스 빌드) |
| macOS (Apple 실리콘) | `tools/package/package_macos.sh` | Mac |

각 스크립트에 필요한 도구는 스크립트 맨 위에 적혀 있습니다.

GitHub Actions (`.github/workflows/build.yml`)에서도 같은 스크립트로 세 가지 배포 파일을 빌드합니다. `v`로 시작하는 태그를 푸시하면
배포 파일을 빌드하여 초안 릴리스에 첨부합니다. 워크플로는 수동으로도 시작할 수 있습니다. 이 경우에는 빌드만 하며, 시작할 때 릴리스 태그를
입력한 경우에만 배포 파일이 초안 릴리스에 첨부됩니다.

### Linux용 TensorRT 플러그인

Linux에서 TensorRT를 사용하려면 플러그인 `librvcn_trt.so`가 `vcclient-server`와 같은 폴더에 있어야 합니다. 빌드에 NVIDIA
SDK가 필요하므로 GitHub Actions에서는 빌드하지 않습니다. 다음 절차로 빌드합니다.

1. 다음을 준비합니다.
   - clang++ 18
   - TensorRT for RTX 1.7.1 SDK (CUDA 12.9용). NVIDIA 개발자 사이트에서 라이선스에 동의한 뒤 내려받습니다.
   - CUDA 12.9 런타임 아카이브 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`). NVIDIA가 공개하는 재배포용 아카이브
     중 하나입니다.
2. 빌드합니다.

   ```sh
   TENSORRT_RTX_ROOT=<TensorRT-RTX-1.7.1.116의 압축을 푼 위치> \
   CUDA_PATH=<cuda_cudart 아카이브의 압축을 푼 위치> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<출력 폴더> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. `<출력 폴더>/librvcn_trt.so`를 배포 파일의 압축을 푼 폴더 (`vcclient-server` 옆)에 넣습니다.

같은 `TENSORRT_RTX_ROOT`와 `CUDA_PATH`를 지정하여 `tools/package/package_linux.sh`를 실행하면 플러그인이 포함된 배포
파일이 만들어집니다 (`VCCLIENT_SKIP_TRT=1`을 지정하면 플러그인이 빠집니다).

플러그인을 넣은 뒤, 실행 시 필요한 NVIDIA 라이브러리는 [GPU 사용하기](#gpu-사용하기)의 설명대로 화면에서 내려받습니다.

## 라이선스

이 소프트웨어는 MIT 라이선스로 배포됩니다 ([LICENSE](LICENSE)). 포함된 소프트웨어의 라이선스는
화면의 "추가 옵션" → "라이선스 정보"와 배포 파일의 `THIRD-PARTY-LICENSES.txt`에서 확인할 수 있습니다.

음성 모델에는 각 제작자가 정한 이용 약관이 있습니다. 모델을 사용할 때와 변환한 오디오를 공개할 때는
그 약관을 따르세요. 다른 사람의 목소리를 본인의 동의 없이 사칭하거나 사람들을 오도할 목적으로 사용하지 마세요.

## 후원

개발을 후원하고 싶으시다면: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
