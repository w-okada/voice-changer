# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Yapay zekâ kullanan, gerçek zamanlı bir ses değiştirici. Python veya PyTorch gerektirmeden kendi çıkarım motoruyla çalışır ve
her indirme yaklaşık 10 MB'tır. Yalnızca CPU ile de çalışır; GPU kullanıldığında gecikme azalır.

v3 baştan yazılmıştır. v2 ve önceki sürümlerin ayarları, verileri ve API'siyle uyumlu değildir.

## Özellikler

- Mikrofon sesinizi gerçek zamanlı dönüştürüp hoparlöre veya sanal bir ses aygıtına gönderme
- Birden fazla ses modeli kaydedip aralarında geçiş yapma (perde ve diğer ayarlar her model için ayrı saklanır)
- İndeks araması (tınıyı eğitim verisine yaklaştırır) ve ötümsüz seslerin korunması
- Başka bir bilgisayarın veya telefonun tarayıcısından kullanma (o tarayıcının mikrofonu ve hoparlörüyle dönüştürür)
- REST ve WebSocket API üzerinden başka uygulamalardan kontrol etme
- Örnek ses modellerini ekrandan indirme
- 14 dil, açık ve koyu tema

### Desteklenen modeller

| Öğe | Destek |
|---|---|
| RVC sürümü | v2 (v1 desteklenmez) |
| F0 (perde) | var / yok |
| Örnekleme hızı | 32 kHz / 40 kHz / 48 kHz |
| Öznitelik çıkarıcı | RVC'nin resmî `hubert_base` modeli (ContentVec) |
| Perde tahmincisi | AstraF0 (varsayılan), RMVPE |
| İndeks | faiss IVF Flat (RVC'nin oluşturduğu `.index` dosyası) |

Öznitelik çıkarıcı olarak Çince, Japonca veya Korece HuBERT, SPIN ya da SPIN v2 kullanılarak Applio ile eğitilmiş modeller de kullanılabilir (gereken
yaklaşık 360 MB'lık dosya, böyle bir model seçtiğinizde indirilir). Applio'nun RefineGAN modelleri (24 kHz / 32 kHz) de kullanılabilir.

### Platformlar ve arka uçlar

| İşletim sistemi | Arka uçlar | Gereksinimler |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML için Direct3D 12 destekli bir GPU gerekir (üretici fark etmez) |
| macOS 14 veya üzeri | Metal | Apple silicon |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 veya üzeri, ALSA. TensorRT için NVIDIA GPU ve sürücüsü gerekir. ROCm için AMD GPU ve ROCm gerekir (deneysel) |

Uygulama penceresi, Windows'ta WebView2 çalışma zamanını (Windows 11 ile birlikte gelir), Linux'ta ise WebKitGTK 4.1'i gerektirir.
Yalnızca sunucuyu başlatıp tarayıcı kullanıyorsanız ikisine de gerek yoktur.

## Dönüştürme hızı (v1 ile karşılaştırma)

Tek bir dönüştürmenin süresi (80 ms'lik parçalar, F0 için RMVPE, indeks yok). Değerler medyandır; parantez içindekiler 99. yüzdeliktir.
Her iki sürüm de aynı makinede, aynı modelle (v2, 40 kHz, F0'lı) çalıştırılmıştır. v1, son 1.5.3 sürümüdür.

![v1 ve v3 dönüştürme süreleri](src/docs/speed-v1-v3.en.svg)

| Makine | Yapılandırma | v1 | v3 | Hızlanma |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (4 çekirdeğe sabitlenmiş) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Dönüştürme süresi parça uzunluğunu (burada 80 ms) aşarsa dönüştürme gerçek zamana yetişemez. v1, CPU'da ve Mac'te
80 ms'yi aşar.

Bu değer, tek bir parçanın işlenme süresidir (HuBERT öznitelik çıkarımı, F0 çıkarımı, sentez, çapraz geçiş ve örnekleme hızı
dönüşümü dâhildir). Dönüştürülen sesi duyana kadar geçen süre (gecikme) değildir. Gecikme, bu süreye aşağıdakilerin eklenmesiyle oluşur.

- Bir parçanın dolmasını bekleme: 0 ile parça uzunluğu arası (burada 0–80 ms; parçanın ilk örnekleri en uzun süre bekler)
- Çıkışın son bölümünün, bir sonraki parçayla çapraz geçiş yapılıp kesinleşene kadar bekletilmesi: çapraz geçiş ve SOLA uzunluklarının toplamı
  (varsayılan olarak 60 ms)
- Örnekleme hızı dönüşümünün gecikmesi (48 kHz giriş ve çıkışta yaklaşık 6 ms)
- Ses aygıtlarının arabellekleri ve ağ üzerinden kullanımda iletim süresi

- v1, Windows ve Mac'te dağıtılan çalıştırılabilir dosyalarla, Linux'ta ise kaynak koddan çalıştırılmıştır. Windows'ta v1 modeli, v1'in kendi
  dışa aktarma işleviyle ONNX'e aktarılmıştır (.pth dosyası olduğu gibi kullanıldığında CPU'da 161.9 ms sürer).
- v1 süresi, HTTP dönüştürme uç noktasının gidiş dönüş süresinden dönüştürmesiz gidiş dönüş süresinin çıkarılmasıyla bulunmuştur. v3 süresini
  sunucunun kendisi ölçer.
- Her koşul bir kez, 30 saniye boyunca ölçülmüştür. Linux'ta TensorRT fp32 ile v3 21.1 ms (21.8) sürer.
- Süreler makineye, modele ve ayarlara göre değişir.

### İndirme boyutu

İndirdiğiniz dosyanın boyutu. v1 için yukarıdaki ölçümde kullanılan paketler esas alınmıştır.

| İşletim sistemi | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (paket yok; kaynak koddan çalışır) | 8.4 MB |

Her iki sürüm de ilk başlatmada dönüştürme için gereken ortak modelleri ayrıca indirir (v3 için yaklaşık 190 MB).

## Kullanım

### 1. İndirme ve başlatma

İşletim sisteminize uygun dosyayı [Releases](https://github.com/w-okada/voice-changer/releases) sayfasından indirip arşivden çıkarın.

| İşletim sistemi | Pencereli | Yalnızca sunucu |
|---|---|---|
| Windows | `vcclient-app.exe` dosyasına çift tıklayın | `vcclient-server.exe` |
| macOS | `VCClient.app` öğesine çift tıklayın | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Yalnızca sunucuyu başlattığınızda tarayıcıda `http://127.0.0.1:18888/` adresini açın. 18888 numaralı bağlantı noktası kullanımdaysa sunucu
bir sonraki boş bağlantı noktasını kullanır; adres, başlangıçta ekrana yazdırılır.

Uygulama kod imzalı değildir.

Bu nedenle indirirken veya başlatırken tarayıcınız, Windows ya da antivirüs yazılımınız uyarı gösterebilir,
bazı antivirüs ürünleri de uygulamayı yanlışlıkla zararlı olarak işaretleyebilir. Yayımlanan dosyalar, bu depodaki kaynak koddan GitHub Actions ile derlenir.

- Windows: SmartScreen uyarı gösterirse "Ek bilgi" → "Yine de çalıştır" seçeneğini kullanın.
- macOS: İlk seferinde `VCClient.app` öğesine sağ tıklayın → "Aç". Yine de açılmazsa
  `xattr -dr com.apple.quarantine VCClient.app` komutunu çalıştırın.

### 2. İlk başlatma

Dönüştürme için gereken ortak modeller (HuBERT ve AstraF0, toplam yaklaşık 190 MB) ilk başlatmada Hugging Face ve GitHub'dan
indirilir. İlerleme ekranda gösterilir.

Uygulamayla birlikte ses modeli gelmez. Aşağıdaki yollardan biriyle bir model hazırlayın:

- **Model yükle**: Bir RVC v2 `.pth` dosyası kaydedin. Yanında bir `.index` dosyası ve simge görseli de ekleyebilirsiniz.
- **Örnekleri al**: İndirilecek örnek ses modellerini seçin. Her birinin kullanım koşulları vardır; sesi kullanmadan önce okuyun.

### 3. Dönüştürme

1. Kutucuğuna basarak bir ses modeli seçin.
2. "Giriş / çıkış" kartındaki "Ses ayarları" bölümünden mikrofonu ve hoparlörü seçin.
3. "Başlat" düğmesine basın.

| Ayar | Anlamı |
|---|---|
| Perde kaydırma | Sesi yarım ton adımlarıyla inceltir veya kalınlaştırır |
| İndeks oranı | Tınının eğitim verisine ne kadar yaklaştırılacağı. 0, aramayı kapatır |
| Koruma | Ötümsüz seslerin (ünsüzler, nefes) aramadan ne kadar korunacağı. 0.5, korumayı kapatır |
| Kalite | Parça uzunluğunu, bağlam uzunluğunu ve birleşim arama aralığını birlikte ayarlar. Kalite arttıkça gecikme de artar |
| Parça uzunluğu | Tek seferde dönüştürülen uzunluk. Kısaldıkça gecikme azalır, yük artar |
| Bağlam uzunluğu | Dönüştürmede dikkate alınan önceki sesin uzunluğu. Uzadıkça sonuç daha kararlı olur, yük artar |

Modele özel ayarlar, değiştirdiğiniz anda seçili modele kaydedilir. "Performans" bölümündeki işleme süresi
parça uzunluğunun altında kaldığı sürece dönüştürme kesintisiz sürer.

### GPU kullanma

Arka ucu "Diğer seçenekler" → "Gelişmiş ayarlar" bölümünden seçin. Yalnızca indirdiğiniz sürümün desteklediği arka uçlar listelenir.

- **Windows (DirectML)** ve **macOS (Metal)** ek kurulum gerektirmez.
- **Windows 10'da DirectML** için daha yeni bir `DirectML.dll` dosyasını kendiniz eklemeniz gerekir. Windows 10 ile gelen dosya çok eskidir
  ve dönüştürme başlatıldığında `DMLCreateDevice1 failed` hatası alınır. NuGet'te [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) sayfasını açın,
  "Download package" bağlantısına tıklayın, indirilen `.nupkg` dosyasının uzantısını `.zip` yapıp arşivi çıkarın ve `bin\x64-win\DirectML.dll` dosyasını
  `vcclient-server.exe` dosyasının bulunduğu klasöre kopyalayın. Uzun süredir güncellenmemiş bir Windows 11 de çok eski bir `DirectML.dll` ile gelir ve aynı adımları gerektirir (hata `the DirectML.dll of this Windows is too old` olur; 3.0.2'ye kadar `CreateOperator(DML type 157, …) failed`). Güncel bir Windows 11'de buna gerek yoktur.
- **Linux (TensorRT)**, NVIDIA sürücüsünü ve indirmeye dâhil olmayan NVIDIA TensorRT-RTX ve CUDA çalışma zamanı kitaplıklarını gerektirir.
  Bunları NVIDIA'nın dağıtımından alıp veri klasörüne kaydetmek için "Gelişmiş ayarlar"ın arka uç bölümündeki indirme düğmesine basın
  (yaklaşık 90 MB indirme, diskte yaklaşık 210 MB).
  İndirmeniz, NVIDIA'nın lisanslarını kabul ettiğiniz anlamına gelir; lisans bağlantıları düğmenin yanındadır.
  Ayrıca Linux indirmesinde TensorRT eklentisi (`librvcn_trt.so`) bulunmaz. Eklenti olmadan TensorRT, arka uç olarak
  listelenmez. TensorRT'yi kullanmak için eklentiyi [Linux için TensorRT eklentisi](#linux-için-tensorrt-eklentisi) bölümünde anlatıldığı gibi derleyip
  indirdiğiniz klasöre koyun.
- **Linux (ROCm, AMD GPU'lar için; deneysel)**, AMD'nin ROCm'unu (HIP çalışma zamanı) gerektirir; bunu kendiniz kurmanız gerekir. Kitaplık
  sırasıyla kitaplık arama yolunda, `$ROCM_PATH/lib` içinde ve `/opt/rocm/lib` içinde aranır; bulunursa rocm arka uç olarak listelenir.
  Model başına derleme yapılmadığından birkaç saniyede başlar. Hassasiyet ayarından bağımsız olarak fp32 ile çalışır.
  Yalnızca Radeon RX 7900 XTX üzerinde denenmiştir (WSL2'de Ubuntu 24.04, ROCm 10.0.0). Aynı ortamda ROCm 10.1 ve 10.2, GPU'ya veri
  aktarılırken takıldı.

Bir ayarı değiştirmek, motorun GPU için yeniden oluşturulmasına yol açar; bu birkaç saniye sürebilir.

### Başka bir aygıttaki tarayıcıdan kullanma

Ekranı gösteren tarayıcının mikrofonu ve hoparlörüyle dönüştürmek için "Giriş / çıkış" kartının modunu "Ağ" olarak ayarlayın.
Başka bir aygıttan açmak için sunucuyu aşağıdaki gibi başlatın ve
`https://<bu bilgisayarın IP adresi>:18888/` adresini açın.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Tarayıcının mikrofonu kullanabilmesi için HTTPS gerekir. Sertifika kendinden imzalı olduğundan tarayıcı uyarı gösterir.
Güvenmediğiniz bir ağda `--token` ile bir parola ekleyin.

## Verilerin saklandığı yer

| İşletim sistemi | Konum |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Burada modeller, ayarlar, ortak modeller, GPU önbellekleri ve günlükler tutulur. Konumu değiştirmek için `--data-dir` seçeneğini kullanın.
"Diğer seçenekler" → "Veri yönetimi" bölümünde kullanım miktarı görülebilir ve veriler sıfırlanabilir.

## API

Ekranda yapılan her şey REST API üzerinden de yapılabilir; ses, WebSocket üzerinden gönderilip alınabilir.

- REST / WebSocket başvurusu: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- Dönüştürme motorunun C API'si (core API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Sunucu seçenekleri: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `src/engines/rvc` | Çıkarım motoru (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Motorun Rust sarmalayıcısı |
| `src/apps/server-core` | Model deposu, ayarlar, ses yönlendirme, dönüştürme iş parçacığı |
| `src/apps/vcclient-server` | REST + WebSocket sunucusu |
| `src/apps/gui` | Ekran (TypeScript + React) ve pencere (Tauri) |

Derleme yönergeleri her klasörün README dosyasındadır.

## Derleme

İndirilen paketler `tools/package/` içindeki betiklerle derlenir. Çıktı `dist-package/` klasörüne yazılır.

| İşletim sistemi | Betik | Nerede derlenir |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (llvm-mingw ile çapraz derleme) |
| macOS (Apple silicon) | `tools/package/package_macos.sh` | Mac |

Her betiğin gerektirdiği araçlar, betiğin başında listelenmiştir.

GitHub Actions (`.github/workflows/build.yml`) üç indirmeyi aynı betiklerle derler. `v` ile başlayan bir etiket gönderildiğinde
paketler derlenip taslak bir sürüme eklenir. İş akışı elle de başlatılabilir; bu durumda yalnızca derleme yapılır ve
paketler ancak bir sürüm etiketi girerseniz taslak sürüme eklenir.

### Linux için TensorRT eklentisi

Linux'ta TensorRT kullanmak için `librvcn_trt.so` eklentisi `vcclient-server` ile aynı klasörde olmalıdır. Derlemek için NVIDIA'nın
SDK'sı gerektiğinden GitHub Actions bu eklentiyi derlemez. Aşağıdaki gibi derleyin.

1. Şunları hazırlayın.
   - clang++ 18
   - TensorRT for RTX 1.7.1 SDK (CUDA 12.9 için). Lisansı kabul ettikten sonra NVIDIA'nın geliştirici sitesinden edinin.
   - CUDA 12.9 çalışma zamanı arşivi (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`); NVIDIA'nın yayımladığı yeniden
     dağıtılabilir arşivlerden biridir.
2. Derleyin.

   ```sh
   TENSORRT_RTX_ROOT=<TensorRT-RTX-1.7.1.116 arşivinin çıkarıldığı klasör> \
   CUDA_PATH=<cuda_cudart arşivinin çıkarıldığı klasör> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<çıktı klasörü> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. `<çıktı klasörü>/librvcn_trt.so` dosyasını, indirdiğiniz paketi çıkardığınız klasöre (`vcclient-server` dosyasının yanına) koyun.

`tools/package/package_linux.sh` betiğini aynı `TENSORRT_RTX_ROOT` ve `CUDA_PATH` değerleriyle çalıştırırsanız eklentiyi içeren bir paket
elde edersiniz (`VCCLIENT_SKIP_TRT=1` eklentiyi dışarıda bırakır).

Eklentiyi yerleştirdikten sonra çalışma zamanında gereken NVIDIA kitaplıklarını, [GPU kullanma](#gpu-kullanma) bölümünde
anlatıldığı gibi ekrandan indirin.

## Lisans

Bu yazılım MIT Lisansı ile yayımlanır ([LICENSE](LICENSE)). Birlikte gelen yazılımların lisansları,
ekrandaki "Diğer seçenekler" → "Lisanslar" bölümünde ve indirilen paketteki `THIRD-PARTY-LICENSES.txt` dosyasında yer alır.

Her ses modelinin, yapımcısı tarafından belirlenen kullanım koşulları vardır. Bir modeli kullanırken ve dönüştürülmüş sesi
yayımlarken bu koşullara uyun. Başka birinin sesini, izni olmadan o kişinin kimliğine bürünmek veya insanları yanıltmak için kullanmayın.

## Destek

Geliştirmeye destek olmak isterseniz: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
