# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Programma quod vocem ope AI statim convertit. Propria machina inferendi currit, sine Python et sine PyTorch, et
quaeque sarcina depromenda circiter 10 MB est. Sola CPU currit; cum GPU mora brevior est.

v3 ex integro rescripta est. Cum optionibus, datis et API editionis v2 priorumque non congruit.

## Facultates

- Vocem microphoni statim convertere et ad megaphona vel ad instrumentum sonorum virtuale mittere
- Plura exemplaria vocis inscribere et inter ea mutare (tonus ceteraeque optiones pro quoque exemplari servantur)
- Quaestio in indice (colorem vocis ad data institutionis admovet) et tutela sonorum sine voce
- Ex navigatro alterius computatri vel telephoni uti (microphono et megaphonis illius navigatri convertit)
- Ex aliis applicationibus per API REST et WebSocket regere
- Exemplaria specimina ex pagina arcessere
- 14 linguae, species clara et obscura

### Exemplaria quae sustinentur

| Res | Quid sustineatur |
|---|---|
| Editio RVC | v2 (v1 non sustinetur) |
| F0 (tonus) | cum / sine |
| Frequentia exemplorum | 32 kHz / 40 kHz / 48 kHz |
| Extractor proprietatum | `hubert_base` officialis RVC (ContentVec) |
| Aestimator toni | AstraF0 (praefinitus), RMVPE |
| Index | faiss IVF Flat (fasciculus `.index` quem RVC scribit) |

Exemplaria in Applio instituta, quae extractore proprietatum HuBERT Sinico, Iaponico vel Coreano, SPIN vel SPIN v2 utuntur, etiam adhiberi possunt (fasciculus necessarius, circiter 360 MB, depromitur cum tale exemplar eligitur). Exemplaria RefineGAN ab Applio facta (24 kHz / 32 kHz) etiam adhiberi possunt.

### Systemata et machinae computandi

| OS | Machinae computandi | Requisita |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML GPU requirit quae Direct3D 12 sustinet (cuiusvis fabricatoris) |
| macOS 14 vel recentior | Metal | Apple silicon |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 vel recentior, ALSA. TensorRT GPU NVIDIA et agitatorem eius requirit. ROCm GPU AMD et ROCm requirit (experimentale) |

Fenestra in Windows WebView2 runtime requirit (in Windows 11 inest), in Linux WebKitGTK 4.1.
Neutrum requiritur cum servum solum incipis et navigatro uteris.

## Celeritas conversionis (cum v1 comparata)

Tempus unius conversionis (segmenta 80 ms, RMVPE ad F0, sine indice). Numeri sunt valores mediani; in parenthesi centilis 99.
Utraque editio in eodem computatro eodemque exemplari (v2, 40 kHz, cum F0) cucurrit. v1 est ultima editio seriei 1.5.3.

![Tempus conversionis v1 et v3](src/docs/speed-v1-v3.en.svg)

| Computatrum | Configuratio | v1 | v3 | Acceleratio |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (4 nucleis affixum) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Cum tempus conversionis longitudinem segmenti (hic 80 ms) excedit, conversio tempus verum sequi non potest. v1 in CPU et in Mac
80 ms excedit.

Hoc est tempus unius segmenti tractandi (continet extractionem proprietatum per HuBERT, extractionem F0, synthesin,
transitum mixtum et conversionem frequentiae exemplorum). Non est mora qua vox conversa serius auditur. Mora est hoc
tempus additis his.

- Exspectatio dum segmentum impletur: a 0 ad longitudinem segmenti (hic a 0 ad 80 ms; initium segmenti diutissime
  exspectat)
- Retentio finis exitus, qui non est certus donec cum segmento sequenti misceatur: longitudo transitus mixti et SOLA
  (60 ms nisi mutatur)
- Mora conversionis frequentiae exemplorum (circiter 6 ms cum initu et exitu 48 kHz)
- Receptacula instrumentorum soni et, per rete, tempus transmissionis

- v1 in Windows et Mac ex fasciculis exsecutabilibus distributis cucurrit, in Linux ex fonte. In Windows exemplar v1 in ONNX
  exportatum est ipsius v1 functione exportandi (.pth non mutatum in CPU 161.9 ms poscit).
- Tempus v1 est iter et reditus per aditum HTTP conversionis, dempto itinere et reditu sine conversione. Tempus v3 servus
  ipse metitur.
- Quaeque condicio semel per 30 secunda mensa est. In Linux v3 cum TensorRT fp32 21.1 ms (21.8) poscit.
- Tempora a computatro, exemplari et optionibus pendent.

### Magnitudo sarcinae

Magnitudo fasciculi quem depromis. Pro v1 hae sunt sarcinae in mensura supra scripta adhibitae.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (sarcina nulla; ex fonte currit) | 8.4 MB |

Utraque editio praeterea exemplaria communia ad conversionem necessaria primo initio depromit (circiter 190 MB pro v3).

## Usus

### 1. Deprome et incipe

Sarcinam systemati tuo aptam ex [Releases](https://github.com/w-okada/voice-changer/releases) deprome et explica.

| OS | Cum fenestra | Servus solus |
|---|---|---|
| Windows | bis preme `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | bis preme `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Cum servum solum incipis, aperi `http://127.0.0.1:18888/` in navigatro. Si portus 18888 in usu est, servus
proximum portum vacuum sumit; inscriptio initio ostenditur.

Applicatio signo codicis non munita est.

Quam ob rem navigatrum, Windows, vel programma antivirale monitum ostendere potest cum applicationem depromis vel incipis,
et quaedam programmata antiviralia eam per errorem notare possunt. Fasciculi editi a GitHub Actions ex fontibus huius repositorii aedificantur.

- Windows: si SmartScreen monitum ostendit, elige "More info" → "Run anyway".
- macOS: prima vice `VCClient.app` dextra bulla preme → "Open". Si ne sic quidem aperitur, exsequere
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. Primum initium

Exemplaria communia ad conversionem necessaria (HuBERT et AstraF0, circiter 190 MB in summa) primo initio ex Hugging Face et GitHub
depromuntur. Progressus in pagina ostenditur.

Nullum exemplar vocis inest. Alterutro modo unum para:

- **Exemplar mitte**: fasciculum `.pth` RVC v2 inscribe. Fasciculum `.index` et imaginem iconis simul addere potes.
- **Specimina arcessere**: exemplaria specimina arcessenda elige. Unicuique condiciones usus sunt; eas lege antequam voce utaris.

### 3. Converte

1. Exemplar vocis elige tessellam eius premendo.
2. Microphonum et megaphona elige in «Optiones soni» tabellae «Initus / exitus».
3. Preme «Incipe».

| Optio | Significatio |
|---|---|
| Mutatio toni | Vocem per semitonia tollit vel deprimit |
| Ratio indicis | Quam valde color vocis ad data institutionis admoveatur. 0 quaestionem tollit |
| Tutela | Quam valde soni sine voce (consonantes, spiritus) a quaestione defendantur. 0.5 eam tollit |
| Qualitas | Longitudinem segmenti, longitudinem contextus et spatium iuncturae quaerendae simul constituit. Qualitas altior moram auget |
| Longitudo segmenti | Longitudo quae una vice convertitur. Brevior moram minuit et onus auget |
| Longitudo contextus | Quantum soni praecedentis conversio respiciat. Longior stabilior est et onus auget |

Optiones singulorum exemplarium, cum eas mutas, in exemplari electo servantur. Conversio sine interruptione sequitur,
dum tempus tractationis in «Efficacia» infra longitudinem segmenti manet.

### GPU adhibere

Machinam computandi elige in «Plures optiones» → «Optiones provectae». Eae tantum ostenduntur quas sarcina deprompta sustinet.

- **Windows (DirectML)** et **macOS (Metal)** nulla alia praeparatione egent.
- **DirectML in Windows 10** recentiorem `DirectML.dll` requirit, quam ipse addere debes. Ea quae cum Windows 10 traditur nimis vetus est,
  et conversio incipiens errore `DMLCreateDevice1 failed` deficit. Aperi [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) apud NuGet, preme
  "Download package", fasciculi `.nupkg` deprompti extensionem in `.zip` muta, eum explica, et `bin\x64-win\DirectML.dll` in eum folliculum transcribe
  qui `vcclient-server.exe` continet. Etiam Windows 11 diu non renovatum `DirectML.dll` nimis veterem habet et eosdem gradus requirit (error est `the DirectML.dll of this Windows is too old`; usque ad 3.0.2 est `CreateOperator(DML type 157, …) failed`). In Windows 11 renovato hoc non opus est.
- **Linux (TensorRT)** agitatorem NVIDIA et bibliothecas NVIDIA TensorRT-RTX et CUDA runtime requirit, quae
  in sarcina non continentur. Preme bullam arcessendi in parte machinae computandi in «Optiones provectae», ut eae
  ex distributione NVIDIA arcessantur et in capsa datorum ponantur (circiter 90 MB arcessenda, circiter 210 MB in disco).
  Eas arcessendo licentiis NVIDIA assentiris; nexus ad licentias iuxta bullam sunt.
  Praeterea sarcina Linux additamentum TensorRT (`librvcn_trt.so`) non continet. Sine eo TensorRT inter machinas
  computandi non ostenditur. Ut TensorRT utaris, additamentum aedifica sicut in
  [Additamentum TensorRT pro Linux](#additamentum-tensorrt-pro-linux) describitur et in capsa sarcinae pone.
- **Linux (ROCm, pro GPU AMD; experimentale)** ROCm ab AMD factum (HIP runtime) requirit, quod ipse instituere debes. Bibliotheca hoc
  ordine quaeritur: in via quaerendarum bibliothecarum, in `$ROCM_PATH/lib`, in `/opt/rocm/lib`; si invenitur, rocm inter machinas
  computandi ostenditur. Nulla compilatio pro singulis exemplaribus fit; itaque paucis secundis incipit. Semper fp32 utitur, quaecumque
  subtilitas electa est. In sola Radeon RX 7900 XTX probatum est (Ubuntu 24.04 in WSL2, ROCm 10.0.0). In eodem ambitu ROCm 10.1 et 10.2,
  dum data ad GPU transferuntur, haeserunt.

Optione mutata machina pro GPU reficitur, quod pauca secunda poscere potest.

### Ex navigatro alterius instrumenti uti

Modum tabellae «Initus / exitus» in «Rete» pone, ut microphono et megaphonis eius navigatri convertatur
quod paginam ostendit. Ut ex alio instrumento aperias, servum sic incipe et aperi
`https://<inscriptio IP huius computatri>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Navigatrum HTTPS requirit ut microphono utatur. Testimonium a se ipso signatum est; itaque navigatrum monitum ostendit.
In rete cui non confidis, verba secreta per `--token` adde.

## Ubi data servantur

| OS | Locus |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Continet exemplaria, optiones, exemplaria communia, thesauros GPU et acta. Utere `--data-dir` ut locum mutes.
«Plures optiones» → «Data administrare» usum ostendit et data restituere potest.

## API

Quidquid pagina facit, per API REST praesto est, et sonus per WebSocket mitti et accipi potest.

- Descriptio REST / WebSocket: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- C API machinae conversionis (core API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Optiones servi: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Structura

| Capsa | Contenta |
|---|---|
| `src/engines/rvc` | Machina inferendi (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Involucrum Rust machinae |
| `src/apps/server-core` | Repositorium exemplarium, optiones, via soni, filum conversionis |
| `src/apps/vcclient-server` | Servus REST + WebSocket |
| `src/apps/gui` | Pagina (TypeScript + React) et fenestra (Tauri) |

Praecepta aedificandi in README cuiusque capsae sunt.

## Aedificatio

Sarcinae scriptis in `tools/package/` positis aedificantur. Exitus in `dist-package/` ponitur.

| OS | Scriptum | Ubi aedificatur |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (aedificatio transversa per llvm-mingw) |
| macOS (Apple silicon) | `tools/package/package_macos.sh` | Mac |

Programmata quibus quodque scriptum eget in capite eius scripti enumerantur.

GitHub Actions (`.github/workflows/build.yml`) tres sarcinas eisdem scriptis aedificat. Signo a `v` incipiente misso
(push), sarcinae aedificantur et editioni adumbratae (draft release) adiunguntur. Opus etiam manu incipi potest; tum
aedificat tantum, et sarcinas editioni adumbratae non adiungit nisi signum editionis (release tag) inscribis.

### Additamentum TensorRT pro Linux

Ut TensorRT in Linux utaris, additamentum `librvcn_trt.so` in eadem capsa ac `vcclient-server` esse debet. Ad id
aedificandum SDK NVIDIA requiritur; itaque GitHub Actions id non aedificat. Sic aedifica.

1. Haec para.
   - clang++ 18
   - SDK TensorRT for RTX 1.7.1 (pro CUDA 12.9). Ex situ NVIDIA ad programmatores destinato, licentia accepta, deprome.
   - Archivum CUDA 12.9 runtime (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), unum ex archivis redistribuendis
     quae NVIDIA publicat.
2. Aedifica.

   ```sh
   TENSORRT_RTX_ROOT=<ubi TensorRT-RTX-1.7.1.116 explicatum est> \
   CUDA_PATH=<ubi archivum cuda_cudart explicatum est> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<capsa exitus> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Pone `<capsa exitus>/librvcn_trt.so` in capsa ubi sarcinam explicasti (iuxta `vcclient-server`).

Si `tools/package/package_linux.sh` cum eisdem `TENSORRT_RTX_ROOT` et `CUDA_PATH` exsequeris, sarcina fit quae
additamentum continet (`VCCLIENT_SKIP_TRT=1` additamentum omittit).

Additamento posito, bibliothecas NVIDIA quae in exsequendo requiruntur ex pagina arcesse, sicut in
[GPU adhibere](#gpu-adhibere) describitur.

## Licentia

Hoc programma sub MIT License editur ([LICENSE](LICENSE)). Licentiae programmatum inclusorum
ostenduntur in «Plures optiones» → «De licentiis» in pagina et in `THIRD-PARTY-LICENSES.txt` sarcinae.

Unicuique exemplari vocis condiciones usus sunt ab auctore eius statutae. Eas serva cum exemplari uteris et cum
sonum conversum publicas. Noli voce alterius sine eius consensu uti ut eum simules vel ut homines fallas.

## Adiuvare

Si opus adiuvare vis: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
