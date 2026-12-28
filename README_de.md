# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Ein Echtzeit-Stimmwandler auf KI-Basis. Er läuft mit einer eigenen Inferenz-Engine ohne Python oder PyTorch, und
jeder Download ist etwa 10 MB groß. Er funktioniert allein mit der CPU; mit einer GPU ist die Latenz geringer.

v3 ist eine Neuentwicklung. Es ist nicht kompatibel mit den Einstellungen, Daten oder der API von v2 und älter.

## Funktionen

- Das Mikrofon in Echtzeit umwandeln und das Ergebnis an Lautsprecher oder ein virtuelles Audiogerät ausgeben
- Mehrere Stimmmodelle registrieren und zwischen ihnen wechseln (Tonhöhe und andere Einstellungen werden pro Modell gespeichert)
- Index-Suche (nähert die Klangfarbe den Trainingsdaten an) und Schutz stimmloser Laute
- Nutzung über einen Browser auf einem anderen PC oder einem Smartphone (wandelt mit Mikrofon und Lautsprechern dieses Browsers um)
- Steuerung aus anderen Anwendungen über eine REST- und WebSocket-API
- Beispiel-Stimmmodelle direkt in der Oberfläche herunterladen
- 14 Sprachen, helles und dunkles Design

### Unterstützte Modelle

| Merkmal | Unterstützung |
|---|---|
| RVC-Version | v2 (v1 wird nicht unterstützt) |
| F0 (Tonhöhe) | mit / ohne |
| Abtastrate | 32 kHz / 40 kHz / 48 kHz |
| Merkmalsextraktor | das offizielle `hubert_base` von RVC (ContentVec) |
| Tonhöhenschätzer | AstraF0 (Standard), RMVPE |
| Index | faiss IVF Flat (die von RVC geschriebene `.index`-Datei) |

Mit Applio trainierte Modelle, die als Merkmalsextraktor das chinesische, japanische oder koreanische HuBERT, SPIN oder SPIN v2 verwenden, können ebenfalls verwendet werden (die dafür nötige Datei, etwa 360 MB, wird heruntergeladen, sobald ein solches Modell ausgewählt wird). RefineGAN-Modelle von Applio (24 kHz / 32 kHz) können ebenfalls verwendet werden.

### Plattformen und Backends

| OS | Backends | Voraussetzungen |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML benötigt eine Direct3D-12-fähige GPU (beliebiger Hersteller) |
| macOS 14 oder neuer | Metal | Apple Silicon |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 oder neuer, ALSA. TensorRT benötigt eine NVIDIA-GPU samt Treiber. ROCm benötigt eine AMD-GPU und ROCm (experimentell) |

Das Fenster benötigt unter Windows die WebView2-Laufzeit (in Windows 11 enthalten) und unter Linux WebKitGTK 4.1.
Beides ist nicht nötig, wenn Sie nur den Server starten und einen Browser verwenden.

## Umwandlungsgeschwindigkeit (im Vergleich zu v1)

Zeit für eine Umwandlung (Chunks von 80 ms, RMVPE für F0, kein Index). Die Werte sind Mediane, in Klammern steht das 99. Perzentil.
Beide Versionen liefen auf demselben Rechner mit demselben Modell (v2, 40 kHz, mit F0). v1 ist die letzte Version der Reihe 1.5.3.

![Umwandlungszeit von v1 und v3](src/docs/speed-v1-v3.en.svg)

| Rechner | Konfiguration | v1 | v3 | Beschleunigung |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (auf 4 Kerne festgelegt) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Wenn die Umwandlungszeit die Chunk-Länge (hier 80 ms) überschreitet, kann die Umwandlung nicht mit der Echtzeit Schritt halten. v1 auf
der CPU und auf dem Mac überschreitet 80 ms.

Dies ist die Zeit für die Verarbeitung eines Chunks (einschließlich HuBERT-Merkmalsextraktion, F0-Extraktion, Synthese,
Crossfade und Abtastratenwandlung). Es ist nicht die Verzögerung, bis Sie die umgewandelte Stimme hören (die Latenz).
Die Latenz ist diese Zeit plus Folgendes.

- Warten, bis ein Chunk gefüllt ist: 0 bis zur Chunk-Länge (hier 0 bis 80 ms; der Anfang eines Chunks wartet am
  längsten)
- Zurückhalten des Endes der Ausgabe, das erst nach dem Crossfade mit dem nächsten Chunk feststeht: Länge von Crossfade
  plus SOLA (standardmäßig 60 ms)
- Verzögerung der Abtastratenwandlung (etwa 6 ms bei Ein- und Ausgabe mit 48 kHz)
- Puffer der Audiogeräte und, über ein Netzwerk, die Übertragungszeit

- v1 lief unter Windows und auf dem Mac mit den verteilten ausführbaren Dateien, unter Linux aus dem Quellcode. Unter Windows wurde das
  v1-Modell mit der Exportfunktion von v1 nach ONNX exportiert (die unveränderte .pth läuft auf der CPU in 161.9 ms).
- Die v1-Zeit ist die Umlaufzeit des HTTP-Endpunkts für die Umwandlung abzüglich der Umlaufzeit ohne Umwandlung. Die v3-Zeit wird vom
  Server selbst gemessen.
- Jede Bedingung wurde einmal 30 Sekunden lang gemessen. Unter Linux benötigt v3 mit TensorRT fp32 21.1 ms (21.8).
- Die Zeiten hängen vom Rechner, vom Modell und von den Einstellungen ab.

### Download-Größe

Größe der Datei, die Sie herunterladen. Für v1 sind dies die Pakete, die in der obigen Messung verwendet wurden.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (kein Paket; läuft aus dem Quellcode) | 8.4 MB |

Beide Versionen laden außerdem beim ersten Start die für die Umwandlung nötigen gemeinsamen Modelle herunter (bei v3 etwa 190 MB).

## Verwendung

### 1. Herunterladen und starten

Laden Sie den Download für Ihr OS von [Releases](https://github.com/w-okada/voice-changer/releases) herunter und entpacken Sie ihn.

| OS | Mit Fenster | Nur Server |
|---|---|---|
| Windows | Doppelklick auf `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | Doppelklick auf `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Wenn Sie nur den Server starten, öffnen Sie `http://127.0.0.1:18888/` in einem Browser. Ist Port 18888 belegt, verwendet der Server
den nächsten freien Port; die Adresse wird beim Start ausgegeben.

Die Anwendung ist nicht codesigniert.

Deshalb können Browser, Windows oder Antivirensoftware beim Herunterladen oder Starten eine Warnung anzeigen,
und manche Antivirenprogramme melden die Dateien fälschlicherweise. Die veröffentlichten Dateien werden von GitHub Actions aus dem Quellcode dieses Repositorys gebaut.

- Windows: Wenn SmartScreen eine Warnung anzeigt, wählen Sie „Weitere Informationen“ → „Trotzdem ausführen“.
- macOS: Beim ersten Mal Rechtsklick auf `VCClient.app` → „Öffnen“. Wenn sie sich trotzdem nicht öffnen lässt, führen Sie
  `xattr -dr com.apple.quarantine VCClient.app` aus.

### 2. Erster Start

Die für die Umwandlung nötigen gemeinsamen Modelle (HuBERT und AstraF0, zusammen etwa 190 MB) werden beim ersten Start von
Hugging Face und GitHub heruntergeladen. Der Fortschritt wird in der Oberfläche angezeigt.

Ein Stimmmodell ist nicht enthalten. Bereiten Sie eines auf einem der beiden Wege vor:

- **Modell hochladen**: eine `.pth`-Datei von RVC v2 registrieren. Sie können eine `.index`-Datei und ein Symbolbild mit hinzufügen.
- **Beispiele holen**: Beispiel-Stimmmodelle zum Herunterladen auswählen. Jedes hat Nutzungsbedingungen; lesen Sie diese, bevor Sie die
  Stimme verwenden.

### 3. Umwandeln

1. Wählen Sie ein Stimmmodell, indem Sie auf seine Kachel drücken.
2. Wählen Sie Mikrofon und Lautsprecher unter „Audioeinstellungen“ in der Karte „Eingabe / Ausgabe“.
3. Drücken Sie „Start“.

| Einstellung | Bedeutung |
|---|---|
| Tonhöhenverschiebung | Hebt oder senkt die Stimme in Halbtonschritten |
| Index-Anteil | Wie stark die Klangfarbe den Trainingsdaten angenähert wird. 0 schaltet die Suche aus |
| Schutz | Wie stark stimmlose Laute (Konsonanten, Atem) vor der Suche geschützt werden. 0.5 schaltet ihn aus |
| Qualität | Stellt Chunk-Länge, Kontextlänge und Suchbereich der Nahtstelle gemeinsam ein. Höhere Qualität erhöht die Verzögerung |
| Chunk-Länge | Die Länge, die auf einmal umgewandelt wird. Kürzer bedeutet weniger Verzögerung und mehr Last |
| Kontextlänge | Wie viel vorangehendes Audio die Umwandlung berücksichtigt. Länger ist stabiler und kostet mehr Last |

Einstellungen pro Modell werden beim Ändern im ausgewählten Modell gespeichert. Die Umwandlung läuft ohne Aussetzer,
wenn die Verarbeitungszeit unter „Leistung“ unter der Chunk-Länge bleibt.

### GPU verwenden

Wählen Sie das Backend unter „Weitere Optionen“ → „Erweiterte Einstellungen“. Es werden nur die Backends aufgeführt, die der Download
unterstützt.

- **Windows (DirectML)** und **macOS (Metal)** benötigen keine zusätzliche Einrichtung.
- **DirectML unter Windows 10** benötigt eine neuere `DirectML.dll`, die Sie selbst hinzufügen. Die mit Windows 10 gelieferte Version ist zu alt,
  und der Start der Umwandlung schlägt mit `DMLCreateDevice1 failed` fehl. Öffnen Sie [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) auf NuGet, klicken Sie auf
  „Download package“, benennen Sie die heruntergeladene `.nupkg`-Datei in `.zip` um, entpacken Sie sie und kopieren Sie `bin\x64-win\DirectML.dll` in den Ordner,
  der `vcclient-server.exe` enthält. Auch ein lange nicht aktualisiertes Windows 11 enthält eine zu alte `DirectML.dll` und benötigt dieselben Schritte (der Fehler lautet `the DirectML.dll of this Windows is too old`; bis 3.0.2 lautet er `CreateOperator(DML type 157, …) failed`). Unter einem aktuellen Windows 11 ist das nicht nötig.
- **Linux (TensorRT)** benötigt den NVIDIA-Treiber sowie die Laufzeitbibliotheken NVIDIA TensorRT-RTX und CUDA, die nicht
  im Download enthalten sind. Drücken Sie im Backend-Abschnitt der „Erweiterten Einstellungen“ die Schaltfläche zum Herunterladen, um
  sie von der NVIDIA-Distribution zu beziehen und im Datenordner zu speichern (etwa 90 MB Download, etwa 210 MB auf dem Datenträger).
  Mit dem Herunterladen akzeptieren Sie die Lizenzen von NVIDIA; die Links zu den Lizenzen stehen neben der Schaltfläche.
  Außerdem enthält der Linux-Download das TensorRT-Plugin (`librvcn_trt.so`) nicht. Ohne das Plugin wird TensorRT nicht
  als Backend aufgeführt. Um TensorRT zu verwenden, bauen Sie das Plugin wie unter
  [TensorRT-Plugin für Linux](#tensorrt-plugin-für-linux) beschrieben und legen Sie es in den Ordner des Downloads.
- **Linux (ROCm, für AMD-GPUs; experimentell)** benötigt AMDs ROCm (die HIP-Laufzeitumgebung), das Sie selbst installieren. Die Bibliothek
  wird der Reihe nach im Bibliothekssuchpfad, in `$ROCM_PATH/lib` und in `/opt/rocm/lib` gesucht; wird sie gefunden, erscheint rocm als
  Backend. Es gibt keine Kompilierung pro Modell, daher startet es in wenigen Sekunden. Unabhängig von der eingestellten Genauigkeit wird
  mit fp32 gerechnet. Getestet wurde es nur mit einer Radeon RX 7900 XTX (Ubuntu 24.04 unter WSL2, ROCm 10.0.0). In derselben Umgebung
  blieben ROCm 10.1 und 10.2 bei der Übertragung zur GPU hängen.

Beim Ändern einer Einstellung wird die Engine für die GPU neu aufgebaut, was einige Sekunden dauern kann.

### Nutzung über einen Browser auf einem anderen Gerät

Stellen Sie den Modus der Karte „Eingabe / Ausgabe“ auf „Netzwerk“, um mit Mikrofon und Lautsprechern des Browsers umzuwandeln,
der die Oberfläche anzeigt. Um sie von einem anderen Gerät aus zu öffnen, starten Sie den Server wie folgt und öffnen Sie
`https://<IP-Adresse dieses PCs>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Ein Browser benötigt HTTPS, um das Mikrofon zu verwenden. Das Zertifikat ist selbstsigniert, daher zeigt der Browser eine Warnung an.
In einem Netzwerk, dem Sie nicht vertrauen, legen Sie mit `--token` eine Passphrase fest.

## Speicherort der Daten

| OS | Ort |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Dort liegen die Modelle, Einstellungen, gemeinsamen Modelle, GPU-Caches und Protokolle. Mit `--data-dir` ändern Sie den Speicherort.
„Weitere Optionen“ → „Datenverwaltung“ zeigt die Belegung an und kann die Daten zurücksetzen.

## API

Alles, was die Oberfläche tut, ist über die REST-API verfügbar, und Audio kann über WebSocket gesendet und empfangen werden.

- Referenz zu REST / WebSocket: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- C-API der Umwandlungs-Engine (Core-API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Server-Optionen: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Aufbau

| Ordner | Inhalt |
|---|---|
| `src/engines/rvc` | Inferenz-Engine (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Rust-Wrapper der Engine |
| `src/apps/server-core` | Modellverwaltung, Einstellungen, Audio-Routing, Umwandlungs-Thread |
| `src/apps/vcclient-server` | REST- und WebSocket-Server |
| `src/apps/gui` | Oberfläche (TypeScript + React) und Fenster (Tauri) |

Die Build-Anleitungen stehen in der README des jeweiligen Ordners.

## Build

Die Downloads werden mit den Skripten in `tools/package/` gebaut. Die Ausgabe landet in `dist-package/`.

| OS | Skript | Build-Umgebung |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (Cross-Build mit llvm-mingw) |
| macOS (Apple Silicon) | `tools/package/package_macos.sh` | Mac |

Die Werkzeuge, die ein Skript benötigt, stehen am Anfang des jeweiligen Skripts.

GitHub Actions (`.github/workflows/build.yml`) baut die drei Downloads mit denselben Skripten. Wird ein Tag gepusht, das
mit `v` beginnt, werden sie gebaut und an einen Release-Entwurf angehängt. Der Workflow kann auch manuell gestartet
werden; dann baut er nur und hängt die Downloads nur dann an einen Release-Entwurf an, wenn Sie ein Release-Tag angeben.

### TensorRT-Plugin für Linux

Um TensorRT unter Linux zu verwenden, muss das Plugin `librvcn_trt.so` im selben Ordner wie `vcclient-server` liegen.
Für den Build wird das SDK von NVIDIA benötigt, daher baut GitHub Actions das Plugin nicht. Bauen Sie es wie folgt.

1. Stellen Sie Folgendes bereit.
   - clang++ 18
   - Das SDK TensorRT for RTX 1.7.1 (für CUDA 12.9). Sie erhalten es auf der Entwicklerseite von NVIDIA, nachdem Sie die
     Lizenz akzeptiert haben.
   - Das Laufzeitarchiv von CUDA 12.9 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), eines der weiterverteilbaren
     Archive, die NVIDIA veröffentlicht.
2. Führen Sie den Build aus.

   ```sh
   TENSORRT_RTX_ROOT=<Ordner, in den TensorRT-RTX-1.7.1.116 entpackt wurde> \
   CUDA_PATH=<Ordner, in den das cuda_cudart-Archiv entpackt wurde> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<Ausgabeordner> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Legen Sie `<Ausgabeordner>/librvcn_trt.so` in den Ordner, in den Sie den Download entpackt haben (neben
   `vcclient-server`).

Wenn Sie `tools/package/package_linux.sh` mit denselben Werten für `TENSORRT_RTX_ROOT` und `CUDA_PATH` ausführen,
entsteht ein Download, der das Plugin enthält (mit `VCCLIENT_SKIP_TRT=1` wird das Plugin weggelassen).

Wenn das Plugin an seinem Platz liegt, laden Sie die zur Laufzeit benötigten NVIDIA-Bibliotheken über die Oberfläche
herunter, wie unter [GPU verwenden](#gpu-verwenden) beschrieben.

## Lizenz

Diese Software steht unter der MIT-Lizenz ([LICENSE](LICENSE)). Die Lizenzen der mitgelieferten Software werden
in der Oberfläche unter „Weitere Optionen“ → „Lizenzinformationen“ und in `THIRD-PARTY-LICENSES.txt` im Download angezeigt.

Für jedes Stimmmodell gelten Nutzungsbedingungen, die sein Autor festgelegt hat. Halten Sie diese ein, wenn Sie ein Modell verwenden und
wenn Sie umgewandeltes Audio veröffentlichen. Verwenden Sie die Stimme einer anderen Person nicht ohne deren Einwilligung, um sich als
diese Person auszugeben oder andere zu täuschen.

## Unterstützung

Wenn Sie die Entwicklung unterstützen möchten: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
