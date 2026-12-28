# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

使用 AI 的实时变声器。它运行在自研的推理引擎上，不需要 Python 或 PyTorch，
每个下载包约 10 MB。仅用 CPU 即可运行，使用 GPU 时延迟更低。

v3 是重写的版本，与 v2 及更早版本的设置、数据和 API 不兼容。

## 功能

- 实时转换麦克风的声音，并输出到扬声器或虚拟音频设备
- 注册多个语音模型并在它们之间切换 (音高等设置按模型保存)
- 索引检索 (使音色更接近训练数据) 和清音保护
- 从另一台 PC 或手机的浏览器使用 (用该浏览器的麦克风和扬声器进行转换)
- 通过 REST 和 WebSocket API 由其他应用程序控制
- 在界面上下载示例语音模型
- 14 种语言，浅色和深色主题

### 支持的模型

| 项目 | 支持情况 |
|---|---|
| RVC 版本 | v2 (不支持 v1) |
| F0 (音高) | 有 / 无 |
| 采样率 | 32 kHz / 40 kHz / 48 kHz |
| 特征提取器 | RVC 官方的 `hubert_base` (ContentVec) |
| 音高估计器 | AstraF0 (默认), RMVPE |
| 索引 | faiss IVF Flat (RVC 输出的 `.index` 文件) |

用 Applio 训练、特征提取器选择中文、日语、韩语 HuBERT、SPIN 或 SPIN v2 的模型也可以使用 (所需文件约 360 MB,在选择这类模型时下载)。Applio 的 RefineGAN 模型 (24 kHz / 32 kHz) 也可以使用。

### 平台与后端

| OS | 后端 | 要求 |
|---|---|---|
| Windows 10 / 11 (x64) | CPU、DirectML | AVX2。DirectML 需要支持 Direct3D 12 的 GPU (不限厂商) |
| macOS 14 或更高版本 | Metal | Apple 芯片 |
| Linux (x86-64) | CPU、TensorRT、ROCm | AVX2、glibc 2.39 或更高版本、ALSA。TensorRT 需要 NVIDIA GPU 和驱动程序。ROCm 需要 AMD GPU 和 ROCm (实验性) |

显示窗口时，Windows 上需要 WebView2 运行时 (Windows 11 已自带)，Linux 上需要 WebKitGTK 4.1。
只启动服务器并通过浏览器使用时，两者都不需要。

## 转换速度 (与 v1 比较)

一次转换 (分块 80 ms，F0 使用 RMVPE，无索引) 所需的时间。数值为中位数，括号内为第 99 百分位数。
两个版本在同一台机器上使用同一个模型 (v2、40 kHz、有 F0) 测量。v1 为 1.5.3 系列的最后一个版本。

![v1 与 v3 的转换时间](src/docs/speed-v1-v3.en.svg)

| 机器 | 配置 | v1 | v3 | 提速 |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (固定为 4 核) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA、fp16 | 8.2 ms (9.6) — TensorRT、fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX、DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

转换时间超过分块长度 (此处为 80 ms) 时，转换就跟不上实时。v1 在 CPU 上和在 Mac 上
都超过了 80 ms。

这个时间是处理一个分块所需的时间 (包括 HuBERT 特征提取、F0 提取、语音合成、交叉淡化和采样率转换)。
它不是声音延后多久才能听到的时间 (延迟)。延迟等于这个时间加上以下各项。

- 等待分块积累的时间：0 到分块长度 (此处为 0 到 80 ms。分块中越靠前的声音等待越久)
- 为了交叉淡化，把尚未确定的输出末尾保留到下一个分块的时间：交叉淡化 + SOLA 的长度 (默认为 60 ms)
- 采样率转换的延迟 (输入输出为 48 kHz 时约 6 ms)
- 音频设备的缓冲区，以及经由网络时的传输时间

- v1 在 Windows 和 Mac 上使用发布的可执行文件运行，在 Linux 上从源码运行。在 Windows 上，v1 的模型是用 v1 自带的导出功能
  导出为 ONNX 的 (直接使用 .pth 时，在 CPU 上为 161.9 ms)。
- v1 的时间是其 HTTP 转换端点的往返时间减去不做转换时的往返时间。v3 的时间由服务器
  自身测量。
- 每个条件测量 1 次，时长 30 秒。在 Linux 上，v3 使用 TensorRT fp32 时为 21.1 ms (21.8)。
- 时间因机器、模型和设置而异。

### 下载大小

需要下载的文件的大小。v1 为上述测量中使用的软件包。

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (无软件包，从源码运行) | 8.4 MB |

此外，两个版本都会在首次启动时下载转换所需的共享模型 (v3 约 190 MB)。

## 使用方法

### 1. 下载并启动

从 [Releases](https://github.com/w-okada/voice-changer/releases) 获取适用于您的 OS 的下载包并解压。

| OS | 带窗口启动 | 仅启动服务器 |
|---|---|---|
| Windows | 双击 `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | 双击 `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

仅启动服务器时，请在浏览器中打开 `http://127.0.0.1:18888/`。如果端口 18888 已被占用，服务器会
使用下一个空闲端口；实际地址会在启动时显示。

本应用程序没有代码签名。

因此，在下载或启动时，浏览器、Windows 或杀毒软件可能会显示警告，
部分杀毒软件也可能误报。发布的文件是由 GitHub Actions 从本仓库的源代码构建的。

- Windows: 如果 SmartScreen 显示警告，请选择“更多信息”→“仍要运行”。
- macOS: 首次启动时，右键单击 `VCClient.app` →“打开”。如果仍然无法打开，请运行
  `xattr -dr com.apple.quarantine VCClient.app`。

### 2. 首次启动

转换所需的共享模型 (HuBERT 和 AstraF0，共约 190 MB) 会在首次启动时从 Hugging Face 和 GitHub 下载。
进度会显示在界面上。

本软件不附带语音模型。请用以下任一方式准备：

- **上传模型**: 注册 RVC v2 的 `.pth` 文件。可以同时添加 `.index` 文件和图标图片。
- **获取示例**: 选择并下载示例语音模型。每个模型都有使用条款，使用声音前请务必阅读。

### 3. 转换

1. 点击语音模型的卡片来选择模型。
2. 在“输入 / 输出”卡片的“音频设置”中选择麦克风和扬声器。
3. 点击“开始”。

| 设置 | 含义 |
|---|---|
| 音高偏移 | 以半音为单位升高或降低音高 |
| 索引比率 | 使音色接近训练数据的强度。设为 0 时不使用检索 |
| 保护 | 保护清音 (辅音、气息) 不受检索影响的强度。设为 0.5 时关闭 |
| 质量 | 同时设置分块长度、上下文长度和接缝搜索范围。质量越高延迟越大 |
| 分块长度 | 每次转换的长度。越短延迟越小，负载越高 |
| 上下文长度 | 转换时参考的前面音频的长度。越长越稳定，负载也越高 |

各模型的设置在更改时会保存到所选模型。只要“性能”中的处理时间保持在分块长度以内，
转换就不会出现断音。

### 使用 GPU

在“更多选项”→“高级设置”中选择后端。只会列出该下载包支持的后端。

- **Windows (DirectML)** 和 **macOS (Metal)** 无需额外准备。
- **在 Windows 10 上使用 DirectML** 时，需要自行放入较新的 `DirectML.dll`。Windows 10 自带的版本过旧，
  直接开始转换会出现 `DMLCreateDevice1 failed` 错误。请打开 NuGet 上的 [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML)，点击
  “Download package”，把下载的 `.nupkg` 的扩展名改为 `.zip` 并解压，然后把其中的 `bin\x64-win\DirectML.dll` 复制到
  `vcclient-server.exe` 所在的文件夹。长期未更新的 Windows 11 自带的 `DirectML.dll` 同样过旧，需要相同的步骤（错误为 `the DirectML.dll of this Windows is too old`；3.0.2 及之前为 `CreateOperator(DML type 157, …) failed`）。已更新的 Windows 11 不需要这样做。
- **Linux (TensorRT)** 需要 NVIDIA 驱动程序以及 NVIDIA TensorRT-RTX 和 CUDA 运行时库，这些库
  不包含在下载包中。点击“高级设置”的后端一栏中的下载按钮，即可从 NVIDIA 的发布源获取它们
  并保存到数据文件夹 (下载约 90 MB，占用磁盘约 210 MB)。
  下载即表示您同意 NVIDIA 的许可证；许可证的链接在按钮旁边。
  此外，Linux 版下载包不包含 TensorRT 插件 (`librvcn_trt.so`)。没有该插件时，后端中不会列出 TensorRT。
  要使用 TensorRT，请按 [Linux 的 TensorRT 插件](#linux-的-tensorrt-插件) 中的步骤构建插件，并将其放入下载包的文件夹。
- **Linux (ROCm，用于 AMD GPU，实验性)** 需要自行安装 AMD 的 ROCm (HIP 运行时)。程序按库搜索路径、`$ROCM_PATH/lib`、
  `/opt/rocm/lib` 的顺序查找，找到后会在后端中列出 rocm。无需为每个模型编译，几秒即可启动。
  无论精度如何设置，都以 fp32 运行。
  仅在 Radeon RX 7900 XTX (WSL2 的 Ubuntu 24.04、ROCm 10.0.0) 上确认过可以运行。在同一环境中，ROCm 10.1 / 10.2 在向 GPU 传输数据时停住。

更改设置后会为 GPU 重新构建引擎，可能需要几秒钟。

### 从其他设备的浏览器使用

将“输入 / 输出”卡片的模式设为“网络”，即可用显示该界面的浏览器的麦克风和扬声器
进行转换。要从其他设备打开，请按如下方式启动服务器，然后打开
`https://<本机的 IP 地址>:18888/`。

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

浏览器需要 HTTPS 才能使用麦克风。证书是自签名的，因此浏览器会显示警告。
在不受信任的网络上，请用 `--token` 设置口令。

## 数据存储位置

| OS | 位置 |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

其中保存模型、设置、共享模型、GPU 缓存和日志。可用 `--data-dir` 更改位置。
在“更多选项”→“数据管理”中可以查看占用空间并重置数据。

## API

界面上的所有操作都可以通过 REST API 完成，音频可以通过 WebSocket 收发。

- REST / WebSocket 参考: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- 转换引擎的 C API (核心 API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- 服务器选项: `vcclient-server --help`、[apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## 目录结构

| 文件夹 | 内容 |
|---|---|
| `src/engines/rvc` | 推理引擎 (C++): CPU (AVX2 / NEON)、DirectML、TensorRT、ROCm、Metal |
| `src/crates/rvcn` | 引擎的 Rust 封装 |
| `src/apps/server-core` | 模型存储、设置、音频路由、转换线程 |
| `src/apps/vcclient-server` | REST + WebSocket 服务器 |
| `src/apps/gui` | 界面 (TypeScript + React) 和窗口 (Tauri) |

构建方法见各文件夹的 README。

## 构建

下载包使用 `tools/package/` 中的脚本构建。输出到 `dist-package/`。

| OS | 脚本 | 构建环境 |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (使用 llvm-mingw 交叉构建) |
| macOS (Apple 芯片) | `tools/package/package_macos.sh` | Mac |

各脚本所需的工具列在脚本开头。

GitHub Actions (`.github/workflows/build.yml`) 使用相同的脚本构建这三个下载包。推送以 `v` 开头的标签时，会构建下载包并将其附加到草稿发布中。
工作流也可以手动启动；此时只进行构建，仅当启动时输入了发布标签，才会将下载包附加到草稿发布中。

### Linux 的 TensorRT 插件

要在 Linux 上使用 TensorRT，插件 `librvcn_trt.so` 必须与 `vcclient-server` 位于同一文件夹。
构建它需要 NVIDIA 的 SDK，因此 GitHub Actions 不构建它。请按以下步骤构建。

1. 准备以下内容。
   - clang++ 18
   - TensorRT for RTX 1.7.1 SDK (适用于 CUDA 12.9)。同意许可证后，从 NVIDIA 的开发者网站获取。
   - CUDA 12.9 运行时归档 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`)，它是 NVIDIA 公开的可再分发归档之一。
2. 构建。

   ```sh
   TENSORRT_RTX_ROOT=<TensorRT-RTX-1.7.1.116 的解压位置> \
   CUDA_PATH=<cuda_cudart 归档的解压位置> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<输出文件夹> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. 将 `<输出文件夹>/librvcn_trt.so` 放入解压下载包的文件夹 (`vcclient-server` 旁边)。

使用相同的 `TENSORRT_RTX_ROOT` 和 `CUDA_PATH` 运行 `tools/package/package_linux.sh`，即可生成包含插件的下载包
(设置 `VCCLIENT_SKIP_TRT=1` 则不包含插件)。

插件放好后，请按 [使用 GPU](#使用-gpu) 中的说明，从界面获取运行时所需的 NVIDIA 库。

## 许可证

本软件以 MIT 许可证发布 ([LICENSE](LICENSE))。所包含软件的许可证可在
界面的“更多选项”→“许可证信息”以及下载包中的 `THIRD-PARTY-LICENSES.txt` 中查看。

每个语音模型都有其作者规定的使用条款。使用模型以及公开转换后的音频时，请遵守这些条款。
请勿在未经本人同意的情况下，使用他人的声音来冒充本人或误导他人。

## 支持

如果您愿意支持开发: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad)。

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
