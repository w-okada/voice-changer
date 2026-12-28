# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Penukar suara masa nyata yang menggunakan AI. Ia berjalan pada enjin inferens sendiri tanpa Python atau PyTorch, dan
setiap muat turun bersaiz kira-kira 10 MB. Ia berfungsi dengan CPU sahaja, dan GPU memberikan kelewatan yang lebih rendah.

v3 ialah versi yang ditulis semula. Ia tidak serasi dengan tetapan, data atau API v2 dan versi sebelumnya.

## Ciri-ciri

- Menukar suara mikrofon dalam masa nyata dan menghantar hasilnya ke pembesar suara atau peranti audio maya
- Mendaftarkan beberapa model suara dan bertukar antara model (pic dan tetapan lain disimpan bagi setiap model)
- Carian indeks (mendekatkan warna suara kepada data latihan) dan perlindungan bunyi tak bersuara
- Menggunakannya dari pelayar pada PC lain atau telefon (menukar dengan mikrofon dan pembesar suara pelayar itu)
- Mengawalnya dari aplikasi lain melalui API REST dan WebSocket
- Memuat turun model suara contoh dari skrin
- 14 bahasa, tema cerah dan gelap

### Model yang disokong

| Perkara | Sokongan |
|---|---|
| Versi RVC | v2 (v1 tidak disokong) |
| F0 (pic) | dengan / tanpa |
| Kadar sampel | 32 kHz / 40 kHz / 48 kHz |
| Pengekstrak ciri | `hubert_base` rasmi RVC (ContentVec) |
| Penganggar pic | AstraF0 (lalai), RMVPE |
| Indeks | faiss IVF Flat (fail `.index` yang dihasilkan oleh RVC) |

Model yang dilatih dengan Applio menggunakan HuBERT bahasa Cina, Jepun atau Korea, SPIN atau SPIN v2 sebagai pengekstrak ciri juga boleh digunakan (fail yang diperlukan, kira-kira 360 MB, dimuat turun apabila anda memilih model sedemikian). Model RefineGAN daripada Applio (24 kHz / 32 kHz) juga boleh digunakan.

### Platform dan backend

| OS | Backend | Keperluan |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML memerlukan GPU Direct3D 12 (mana-mana pengeluar) |
| macOS 14 atau lebih baharu | Metal | Apple silicon |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 atau lebih baharu, ALSA. TensorRT memerlukan GPU dan pemacu NVIDIA. ROCm memerlukan GPU AMD dan ROCm (eksperimen) |

Tetingkap memerlukan masa jalan WebView2 pada Windows (disertakan dalam Windows 11) dan WebKitGTK 4.1 pada Linux.
Kedua-duanya tidak diperlukan jika anda hanya memulakan pelayan dan menggunakan pelayar.

## Kelajuan penukaran (berbanding v1)

Masa untuk satu penukaran (cebisan 80 ms, RMVPE untuk F0, tanpa indeks). Angka ialah median, dengan persentil ke-99 dalam kurungan.
Kedua-dua versi dijalankan pada mesin yang sama dengan model yang sama (v2, 40 kHz, dengan F0). v1 ialah keluaran 1.5.3 yang terakhir.

![Masa penukaran v1 dan v3](src/docs/speed-v1-v3.en.svg)

| Mesin | Konfigurasi | v1 | v3 | Peningkatan kelajuan |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (ditetapkan kepada 4 teras) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Apabila masa penukaran melebihi panjang cebisan (80 ms di sini), penukaran tidak dapat mengikuti masa nyata. v1 pada CPU dan pada Mac
melebihi 80 ms.

Ini ialah masa untuk memproses satu cebisan (termasuk pengekstrakan ciri HuBERT, pengekstrakan F0, sintesis, pudar
silang dan penukaran kadar sampel). Ini bukan lengah sebelum anda mendengar suara yang telah ditukar (kependaman).
Kependaman ialah masa ini ditambah dengan perkara berikut.

- Menunggu cebisan terisi: 0 hingga panjang cebisan (0 hingga 80 ms di sini; bunyi di awal cebisan menunggu paling lama)
- Menahan hujung output, yang belum muktamad sehingga dipudar silang dengan cebisan seterusnya: panjang pudar silang
  ditambah SOLA (60 ms secara lalai)
- Lengah penukaran kadar sampel (kira-kira 6 ms dengan input dan output 48 kHz)
- Penimbal peranti audio dan, melalui rangkaian, masa penghantaran

- v1 dijalankan daripada fail boleh laku yang diedarkan pada Windows dan Mac, dan daripada kod sumber pada Linux. Pada Windows, model v1
  dieksport ke ONNX dengan fungsi eksport v1 sendiri (.pth tanpa diubah berjalan pada CPU dalam 161.9 ms).
- Masa v1 ialah masa pergi balik titik akhir penukaran HTTP ditolak masa pergi balik tanpa penukaran. Masa v3 diukur oleh
  pelayan itu sendiri.
- Setiap keadaan diukur sekali selama 30 saat. Pada Linux, v3 dengan TensorRT fp32 mengambil masa 21.1 ms (21.8).
- Masa bergantung pada mesin, model dan tetapan.

### Saiz muat turun

Saiz fail yang anda muat turun. Bagi v1, ini ialah pakej yang digunakan dalam pengukuran di atas.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (tiada pakej; dijalankan daripada kod sumber) | 8.4 MB |

Selain itu, kedua-dua versi memuat turun model kongsi yang diperlukan untuk penukaran semasa permulaan pertama (kira-kira 190 MB bagi v3).

## Cara penggunaan

### 1. Muat turun dan mulakan

Dapatkan muat turun untuk OS anda daripada [Releases](https://github.com/w-okada/voice-changer/releases) dan ekstrak fail itu.

| OS | Dengan tetingkap | Pelayan sahaja |
|---|---|---|
| Windows | klik dua kali `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | klik dua kali `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Jika anda hanya memulakan pelayan, buka `http://127.0.0.1:18888/` dalam pelayar. Jika port 18888 sedang digunakan, pelayan
mengambil port kosong yang seterusnya; alamatnya dipaparkan semasa pelayan bermula.

Aplikasi ini tidak ditandatangani kod.

Oleh itu, pelayar, Windows atau perisian antivirus mungkin memaparkan amaran semasa anda memuat turun atau memulakannya,
dan sesetengah perisian antivirus mungkin mengesannya secara silap. Fail yang diedarkan dibina daripada kod sumber dalam repositori ini oleh GitHub Actions.

- Windows: jika SmartScreen memaparkan amaran, pilih "More info" → "Run anyway".
- macOS: pada kali pertama, klik kanan `VCClient.app` → "Open". Jika masih tidak dapat dibuka, jalankan
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. Permulaan pertama

Model kongsi yang diperlukan untuk penukaran (HuBERT dan AstraF0, kira-kira 190 MB kesemuanya) dimuat turun dari Hugging Face dan GitHub
semasa permulaan pertama. Kemajuannya dipaparkan pada skrin.

Tiada model suara disertakan. Sediakan model dengan salah satu cara berikut:

- **Muat naik model**: daftarkan fail `.pth` RVC v2. Anda boleh menambah fail `.index` dan imej ikon bersamanya.
- **Dapatkan contoh**: pilih model suara contoh untuk dimuat turun. Setiap model mempunyai terma penggunaan; sila baca sebelum
  menggunakan suara tersebut.

### 3. Tukar suara

1. Pilih model suara dengan menekan jubinnya.
2. Pilih mikrofon dan pembesar suara dalam "Tetapan audio" pada kad "Input / output".
3. Tekan "Mula".

| Tetapan | Maksud |
|---|---|
| Anjakan pic | Menaikkan atau menurunkan suara dalam unit semiton |
| Nisbah indeks | Sejauh mana warna suara didekatkan kepada data latihan. 0 mematikan carian |
| Perlindungan | Sejauh mana bunyi tak bersuara (konsonan, nafas) dilindungi daripada kesan carian. 0.5 mematikannya |
| Kualiti | Menetapkan panjang cebisan, panjang konteks dan julat carian sambungan sekali gus. Kualiti lebih tinggi menambah kelewatan |
| Panjang cebisan | Panjang yang ditukar pada satu-satu masa. Lebih pendek bermakna kurang kelewatan dan lebih beban |
| Panjang konteks | Panjang audio sebelumnya yang dirujuk semasa penukaran. Lebih panjang lebih stabil dan lebih membebankan |

Tetapan bagi setiap model disimpan pada model yang dipilih apabila anda mengubahnya. Penukaran berjalan tanpa terputus-putus
selagi masa pemprosesan dalam "Prestasi" kekal di bawah panjang cebisan.

### Menggunakan GPU

Pilih backend dalam "Pilihan lain" → "Tetapan lanjutan". Hanya backend yang disokong oleh muat turun itu disenaraikan.

- **Windows (DirectML)** dan **macOS (Metal)** tidak memerlukan persediaan tambahan.
- **DirectML pada Windows 10** memerlukan `DirectML.dll` yang lebih baharu, yang perlu anda tambah sendiri. Fail yang disertakan dengan Windows 10 terlalu lama,
  dan penukaran gagal dimulakan dengan ralat `DMLCreateDevice1 failed`. Buka [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) di NuGet, klik
  "Download package", tukar sambungan fail `.nupkg` yang dimuat turun kepada `.zip`, ekstrak, dan salin `bin\x64-win\DirectML.dll` ke dalam folder
  yang mengandungi `vcclient-server.exe`. Windows 11 yang sudah lama tidak dikemas kini juga mempunyai `DirectML.dll` yang terlalu lama dan memerlukan langkah yang sama (ralatnya ialah `the DirectML.dll of this Windows is too old`; sehingga 3.0.2 ialah `CreateOperator(DML type 157, …) failed`). Windows 11 yang dikemas kini tidak memerlukannya.
- **Linux (TensorRT)** memerlukan pemacu NVIDIA serta pustaka masa jalan NVIDIA TensorRT-RTX dan CUDA, yang
  tidak disertakan dalam muat turun. Tekan butang muat turun di bahagian backend dalam "Tetapan lanjutan" untuk mendapatkannya
  daripada sumber pengedaran NVIDIA dan menyimpannya dalam folder data (kira-kira 90 MB untuk dimuat turun, kira-kira 210 MB pada cakera).
  Dengan memuat turun, anda bersetuju dengan lesen NVIDIA; pautan ke lesen itu terletak di sebelah butang.
  Selain itu, muat turun Linux tidak menyertakan pemalam TensorRT (`librvcn_trt.so`). Tanpanya, TensorRT tidak
  disenaraikan sebagai backend. Untuk menggunakan TensorRT, bina pemalam itu seperti yang diterangkan dalam
  [Pemalam TensorRT untuk Linux](#pemalam-tensorrt-untuk-linux) dan letakkannya dalam folder muat turun.
- **Linux (ROCm, untuk GPU AMD; eksperimen)** memerlukan ROCm daripada AMD (masa jalan HIP), yang perlu anda pasang sendiri. Pustaka
  dicari mengikut turutan dalam laluan carian pustaka, `$ROCM_PATH/lib` dan `/opt/rocm/lib`; jika dijumpai, rocm disenaraikan sebagai
  backend. Tiada kompilasi bagi setiap model, jadi ia bermula dalam beberapa saat. Ia berjalan dalam fp32 tanpa mengira tetapan
  kepersisan. Ia hanya diuji pada Radeon RX 7900 XTX (Ubuntu 24.04 pada WSL2, ROCm 10.0.0). Dalam persekitaran yang sama, ROCm 10.1 dan
  10.2 tergantung semasa memindahkan data ke GPU.

Mengubah tetapan akan membina semula enjin untuk GPU, dan ini boleh mengambil masa beberapa saat.

### Menggunakannya dari pelayar pada peranti lain

Tetapkan mod kad "Input / output" kepada "Rangkaian" untuk menukar suara dengan mikrofon dan pembesar suara pelayar
yang memaparkan skrin itu. Untuk membukanya dari peranti lain, mulakan pelayan seperti berikut dan buka
`https://<alamat IP PC ini>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Pelayar memerlukan HTTPS untuk menggunakan mikrofon. Sijilnya ditandatangani sendiri, jadi pelayar akan memaparkan amaran.
Pada rangkaian yang tidak anda percayai, tambahkan frasa laluan dengan `--token`.

## Lokasi penyimpanan data

| OS | Lokasi |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Ia menyimpan model, tetapan, model kongsi, cache GPU dan log. Gunakan `--data-dir` untuk menukar lokasi.
"Pilihan lain" → "Pengurusan data" memaparkan penggunaan dan boleh menetapkan semula data.

## API

Semua yang dilakukan oleh skrin boleh dilakukan melalui API REST, dan audio boleh dihantar dan diterima melalui WebSocket.

- Rujukan REST / WebSocket: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- API C bagi enjin penukaran (API teras): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Pilihan pelayan: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Susun atur

| Folder | Kandungan |
|---|---|
| `src/engines/rvc` | Enjin inferens (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Pembalut Rust bagi enjin |
| `src/apps/server-core` | Stor model, tetapan, penghalaan audio, bebenang penukaran |
| `src/apps/vcclient-server` | Pelayan REST + WebSocket |
| `src/apps/gui` | Skrin (TypeScript + React) dan tetingkap (Tauri) |

Arahan binaan terdapat dalam README setiap folder.

## Binaan

Muat turun dibina dengan skrip dalam `tools/package/`. Output disimpan dalam `dist-package/`.

| OS | Skrip | Tempat membina |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (binaan silang dengan llvm-mingw) |
| macOS (Apple silicon) | `tools/package/package_macos.sh` | Mac |

Alatan yang diperlukan oleh setiap skrip disenaraikan di bahagian atas skrip itu.

GitHub Actions (`.github/workflows/build.yml`) membina ketiga-tiga muat turun dengan skrip yang sama. Apabila tag yang
bermula dengan `v` ditolak (push), muat turun itu dibina dan dilampirkan pada keluaran draf. Aliran kerja itu juga boleh
dimulakan secara manual; dalam hal itu ia hanya membina, dan melampirkan muat turun itu pada keluaran draf hanya jika
anda memasukkan tag keluaran.

### Pemalam TensorRT untuk Linux

Untuk menggunakan TensorRT pada Linux, pemalam `librvcn_trt.so` mesti berada dalam folder yang sama dengan
`vcclient-server`. Pembinaannya memerlukan SDK NVIDIA, jadi GitHub Actions tidak membinanya. Bina pemalam itu seperti
berikut.

1. Sediakan perkara berikut.
   - clang++ 18
   - SDK TensorRT for RTX 1.7.1 (untuk CUDA 12.9). Dapatkannya daripada laman pembangun NVIDIA selepas menerima lesen.
   - Arkib masa jalan CUDA 12.9 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), salah satu arkib boleh edar semula
     yang diterbitkan oleh NVIDIA.
2. Bina.

   ```sh
   TENSORRT_RTX_ROOT=<tempat TensorRT-RTX-1.7.1.116 diekstrak> \
   CUDA_PATH=<tempat arkib cuda_cudart diekstrak> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<folder output> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Letakkan `<folder output>/librvcn_trt.so` dalam folder tempat anda mengekstrak muat turun (di sebelah
   `vcclient-server`).

Menjalankan `tools/package/package_linux.sh` dengan `TENSORRT_RTX_ROOT` dan `CUDA_PATH` yang sama menghasilkan muat
turun yang menyertakan pemalam (`VCCLIENT_SKIP_TRT=1` mengecualikan pemalam).

Selepas pemalam diletakkan, dapatkan pustaka NVIDIA yang diperlukan semasa masa jalan melalui skrin, seperti yang
diterangkan dalam [Menggunakan GPU](#menggunakan-gpu).

## Lesen

Perisian ini dikeluarkan di bawah Lesen MIT ([LICENSE](LICENSE)). Lesen perisian yang disertakan
dipaparkan dalam "Pilihan lain" → "Maklumat lesen" pada skrin dan dalam `THIRD-PARTY-LICENSES.txt` dalam muat turun.

Setiap model suara mempunyai terma penggunaan yang ditetapkan oleh penciptanya. Patuhi terma itu apabila anda menggunakan model dan
apabila anda menerbitkan audio yang telah ditukar. Jangan gunakan suara orang lain tanpa persetujuan mereka untuk menyamar sebagai
mereka atau untuk mengelirukan orang.

## Sokongan

Jika anda ingin menyokong pembangunan: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
