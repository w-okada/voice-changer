# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Un cambia-voce in tempo reale basato sull'IA. Funziona con un proprio motore di inferenza, senza Python né PyTorch, e
ogni download è di circa 10 MB. Funziona con la sola CPU, e con una GPU la latenza è inferiore.

La v3 è una riscrittura. Non è compatibile con le impostazioni, i dati o l'API della v2 e delle versioni precedenti.

## Funzionalità

- Convertire il microfono in tempo reale e inviare il risultato agli altoparlanti o a un dispositivo audio virtuale
- Registrare più modelli vocali e passare dall'uno all'altro (l'intonazione e le altre impostazioni vengono salvate per ogni modello)
- Ricerca nell'indice (avvicina il timbro ai dati di addestramento) e protezione dei suoni sordi
- Uso da un browser su un altro PC o su un telefono (converte con il microfono e gli altoparlanti di quel browser)
- Controllo da altre applicazioni tramite un'API REST e WebSocket
- Download di modelli vocali di esempio dall'interfaccia
- 14 lingue, temi chiaro e scuro

### Modelli supportati

| Voce | Supporto |
|---|---|
| Versione di RVC | v2 (la v1 non è supportata) |
| F0 (intonazione) | con / senza |
| Frequenza di campionamento | 32 kHz / 40 kHz / 48 kHz |
| Estrattore di caratteristiche | `hubert_base` ufficiale di RVC (ContentVec) |
| Stimatore dell'intonazione | AstraF0 (predefinito), RMVPE |
| Indice | faiss IVF Flat (il file `.index` scritto da RVC) |

Si possono usare anche i modelli addestrati con Applio che usano come estrattore di caratteristiche l'HuBERT cinese, giapponese o coreano, SPIN o SPIN v2 (il file necessario, di circa 360 MB, viene scaricato quando si seleziona un modello di questo tipo). Si possono usare anche i modelli RefineGAN di Applio (24 kHz / 32 kHz).

### Piattaforme e backend

| OS | Backend | Requisiti |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML richiede una GPU compatibile con Direct3D 12 (di qualsiasi produttore) |
| macOS 14 o successivo | Metal | Chip Apple |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 o successivo, ALSA. TensorRT richiede una GPU NVIDIA e il relativo driver. ROCm richiede una GPU AMD e ROCm (sperimentale) |

La finestra richiede il runtime WebView2 su Windows (incluso in Windows 11) e WebKitGTK 4.1 su Linux.
Nessuno dei due è necessario se si avvia solo il server e si usa un browser.

## Velocità di conversione (rispetto alla v1)

Tempo di una conversione (blocchi da 80 ms, RMVPE per F0, senza indice). I valori sono mediane, con il 99º percentile tra parentesi.
Entrambe le versioni sono state eseguite sulla stessa macchina con lo stesso modello (v2, 40 kHz, con F0). La v1 è l'ultima versione
della serie 1.5.3.

![Tempo di conversione della v1 e della v3](src/docs/speed-v1-v3.en.svg)

| Macchina | Configurazione | v1 | v3 | Accelerazione |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (vincolato a 4 core) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Quando il tempo di conversione supera la lunghezza del blocco (qui 80 ms), la conversione non riesce a tenere il passo con il tempo
reale. La v1 su CPU e su Mac supera gli 80 ms.

Questo è il tempo di elaborazione di un blocco (comprende l'estrazione delle caratteristiche con HuBERT, l'estrazione di
F0, la sintesi, la dissolvenza incrociata e la conversione della frequenza di campionamento). Non è il ritardo con cui
si sente la voce convertita (la latenza). La latenza è questo tempo più quanto segue.

- Attesa che il blocco si riempia: da 0 alla lunghezza del blocco (qui da 0 a 80 ms; l'inizio del blocco attende più a
  lungo)
- Trattenimento della coda dell'uscita, che non è definitiva finché non viene dissolta con il blocco successivo:
  lunghezza della dissolvenza incrociata più SOLA (60 ms per impostazione predefinita)
- Ritardo della conversione della frequenza di campionamento (circa 6 ms con ingresso e uscita a 48 kHz)
- Buffer dei dispositivi audio e, attraverso una rete, tempo di trasmissione

- La v1 è stata eseguita dagli eseguibili distribuiti su Windows e Mac, e dai sorgenti su Linux. Su Windows, il modello della v1 è stato
  esportato in ONNX con la funzione di esportazione della v1 stessa (il .pth così com'è gira su CPU in 161.9 ms).
- Il tempo della v1 è il tempo di andata e ritorno del suo endpoint HTTP di conversione, meno quello di andata e ritorno senza
  conversione. Il tempo della v3 è misurato dal server stesso.
- Ogni condizione è stata misurata una volta per 30 secondi. Su Linux, la v3 con TensorRT fp32 impiega 21.1 ms (21.8).
- I tempi dipendono dalla macchina, dal modello e dalle impostazioni.

### Dimensione del download

Dimensione del file da scaricare. Per la v1 si tratta dei pacchetti usati nella misurazione qui sopra.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (nessun pacchetto; si esegue dai sorgenti) | 8.4 MB |

Entrambe le versioni scaricano inoltre, al primo avvio, i modelli condivisi necessari alla conversione (circa 190 MB per la v3).

## Utilizzo

### 1. Scaricare e avviare

Scaricare il pacchetto per il proprio OS da [Releases](https://github.com/w-okada/voice-changer/releases) ed estrarlo.

| OS | Con finestra | Solo server |
|---|---|---|
| Windows | doppio clic su `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | doppio clic su `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Se si avvia solo il server, aprire `http://127.0.0.1:18888/` in un browser. Se la porta 18888 è in uso, il server
usa la successiva porta libera; l'indirizzo viene mostrato all'avvio.

L'applicazione non è firmata.

Per questo motivo il browser, Windows o il software antivirus possono mostrare un avviso durante il download o l'avvio,
e alcuni antivirus possono segnalarla per errore. I file pubblicati sono compilati da GitHub Actions a partire dal codice sorgente di questo repository.

- Windows: se SmartScreen mostra un avviso, scegliere «Ulteriori informazioni» → «Esegui comunque».
- macOS: la prima volta, fare clic con il pulsante destro su `VCClient.app` → «Apri». Se ancora non si apre, eseguire
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. Primo avvio

I modelli condivisi necessari alla conversione (HuBERT e AstraF0, circa 190 MB in totale) vengono scaricati da Hugging Face e GitHub
al primo avvio. L'avanzamento è mostrato sullo schermo.

Non è incluso alcun modello vocale. Prepararne uno in uno dei due modi seguenti:

- **Carica modello**: registra un file `.pth` di RVC v2. Insieme si possono aggiungere un file `.index` e un'immagine per l'icona.
- **Scarica esempi**: scegliere i modelli vocali di esempio da scaricare. Ognuno ha le proprie condizioni d'uso; leggerle prima di
  usare la voce.

### 3. Convertire

1. Selezionare un modello vocale premendo il suo riquadro.
2. Scegliere il microfono e gli altoparlanti in «Impostazioni audio» della scheda «Ingresso / uscita».
3. Premere «Avvia».

| Impostazione | Significato |
|---|---|
| Trasposizione | Alza o abbassa la voce a passi di un semitono |
| Rapporto dell'indice | Quanto il timbro viene avvicinato ai dati di addestramento. 0 disattiva la ricerca |
| Protezione | Quanto i suoni sordi (consonanti, respiro) vengono protetti dalla ricerca. 0.5 la disattiva |
| Qualità | Imposta insieme la lunghezza del blocco, quella del contesto e l'intervallo di ricerca della giunzione. Una qualità maggiore aggiunge ritardo |
| Lunghezza del blocco | La lunghezza convertita in una volta. Più è breve, minore è il ritardo e maggiore il carico |
| Lunghezza del contesto | Quanto audio precedente viene considerato dalla conversione. Più è lunga, più è stabile e maggiore è il carico |

Le impostazioni per modello vengono salvate nel modello selezionato quando le si modifica. La conversione procede senza interruzioni
quando il tempo di elaborazione in «Prestazioni» resta inferiore alla lunghezza del blocco.

### Usare una GPU

Scegliere il backend in «Altre opzioni» → «Impostazioni avanzate». Sono elencati solo i backend supportati dal pacchetto scaricato.

- **Windows (DirectML)** e **macOS (Metal)** non richiedono alcuna configurazione aggiuntiva.
- **DirectML su Windows 10** richiede una `DirectML.dll` più recente, da aggiungere manualmente. Quella fornita con Windows 10 è troppo vecchia,
  e l'avvio della conversione fallisce con `DMLCreateDevice1 failed`. Aprire [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) su NuGet, fare clic su
  «Download package», rinominare il file `.nupkg` scaricato in `.zip`, estrarlo e copiare `bin\x64-win\DirectML.dll` nella cartella
  che contiene `vcclient-server.exe`. Anche un Windows 11 non aggiornato da molto tempo include una `DirectML.dll` troppo vecchia e richiede gli stessi passaggi (l'errore è `the DirectML.dll of this Windows is too old`; fino alla 3.0.2 è `CreateOperator(DML type 157, …) failed`). Su un Windows 11 aggiornato non è necessario.
- **Linux (TensorRT)** richiede il driver NVIDIA e le librerie di runtime NVIDIA TensorRT-RTX e CUDA, che
  non sono incluse nel download. Premere il pulsante di download nella sezione del backend delle «Impostazioni avanzate» per ottenerle
  dalla distribuzione di NVIDIA e salvarle nella cartella dei dati (circa 90 MB da scaricare, circa 210 MB su disco).
  Scaricandole si accettano le licenze di NVIDIA; i link alle licenze si trovano accanto al pulsante.
  Inoltre, il download per Linux non include il plugin TensorRT (`librvcn_trt.so`). Senza il plugin, TensorRT non
  compare tra i backend. Per usare TensorRT, creare il plugin come descritto in
  [Plugin TensorRT per Linux](#plugin-tensorrt-per-linux) e metterlo nella cartella del pacchetto scaricato.
- **Linux (ROCm, per GPU AMD; sperimentale)** richiede ROCm di AMD (il runtime HIP), da installare manualmente. La libreria viene cercata,
  nell'ordine, nel percorso di ricerca delle librerie, in `$ROCM_PATH/lib` e in `/opt/rocm/lib`; se viene trovata, rocm compare tra i
  backend. Non c'è compilazione per ogni modello, quindi l'avvio richiede pochi secondi. Funziona in fp32 qualunque sia l'impostazione
  della precisione. È stato provato solo su una Radeon RX 7900 XTX (Ubuntu 24.04 su WSL2, ROCm 10.0.0). Nello stesso ambiente, ROCm 10.1
  e 10.2 si sono bloccati durante il trasferimento dei dati alla GPU.

La modifica di un'impostazione ricostruisce il motore per la GPU, il che può richiedere alcuni secondi.

### Uso da un browser su un altro dispositivo

Impostare la modalità della scheda «Ingresso / uscita» su «Rete» per convertire con il microfono e gli altoparlanti del browser
che mostra l'interfaccia. Per aprirla da un altro dispositivo, avviare il server come segue e aprire
`https://<indirizzo IP di questo PC>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Un browser richiede HTTPS per usare il microfono. Il certificato è autofirmato, quindi il browser mostra un avviso.
Su una rete non attendibile, aggiungere una passphrase con `--token`.

## Dove vengono salvati i dati

| OS | Posizione |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Contiene i modelli, le impostazioni, i modelli condivisi, le cache della GPU e i log. Usare `--data-dir` per cambiare la posizione.
«Altre opzioni» → «Gestione dati» mostra lo spazio occupato e permette di reimpostare i dati.

## API

Tutto ciò che fa l'interfaccia è disponibile tramite l'API REST, e l'audio può essere inviato e ricevuto tramite WebSocket.

- Riferimento REST / WebSocket: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- API C del motore di conversione (API core): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Opzioni del server: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Struttura

| Cartella | Contenuto |
|---|---|
| `src/engines/rvc` | Motore di inferenza (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Wrapper Rust del motore |
| `src/apps/server-core` | Gestione dei modelli, impostazioni, instradamento dell'audio, thread di conversione |
| `src/apps/vcclient-server` | Server REST + WebSocket |
| `src/apps/gui` | Interfaccia (TypeScript + React) e finestra (Tauri) |

Le istruzioni di build si trovano nel README di ciascuna cartella.

## Build

I pacchetti vengono creati con gli script in `tools/package/`. L'output viene scritto in `dist-package/`.

| OS | Script | Dove eseguire la build |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (cross-build con llvm-mingw) |
| macOS (chip Apple) | `tools/package/package_macos.sh` | Mac |

Gli strumenti richiesti da ciascuno script sono elencati all'inizio dello script.

GitHub Actions (`.github/workflows/build.yml`) crea i tre pacchetti con gli stessi script. Il push di un tag che inizia
con `v` li crea e li allega a una release in bozza. Il workflow si può anche avviare manualmente; in tal caso crea
soltanto i pacchetti, e li allega a una release in bozza solo se si inserisce un tag di release.

### Plugin TensorRT per Linux

Per usare TensorRT su Linux, il plugin `librvcn_trt.so` deve trovarsi nella stessa cartella di `vcclient-server`. La sua
build richiede l'SDK di NVIDIA, quindi GitHub Actions non lo crea. Crearlo come segue.

1. Preparare quanto segue.
   - clang++ 18
   - L'SDK TensorRT for RTX 1.7.1 (per CUDA 12.9). Scaricarlo dal sito per sviluppatori di NVIDIA dopo aver accettato la
     licenza.
   - L'archivio del runtime CUDA 12.9 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), uno degli archivi
     ridistribuibili pubblicati da NVIDIA.
2. Eseguire la build.

   ```sh
   TENSORRT_RTX_ROOT=<cartella in cui è stato estratto TensorRT-RTX-1.7.1.116> \
   CUDA_PATH=<cartella in cui è stato estratto l'archivio cuda_cudart> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<cartella di output> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Mettere `<cartella di output>/librvcn_trt.so` nella cartella in cui è stato estratto il pacchetto (accanto a
   `vcclient-server`).

Eseguendo `tools/package/package_linux.sh` con gli stessi `TENSORRT_RTX_ROOT` e `CUDA_PATH` si ottiene un pacchetto che
include il plugin (con `VCCLIENT_SKIP_TRT=1` il plugin viene escluso).

Una volta posizionato il plugin, scaricare dall'interfaccia le librerie NVIDIA necessarie in fase di esecuzione, come
descritto in [Usare una GPU](#usare-una-gpu).

## Licenza

Questo software è rilasciato con licenza MIT ([LICENSE](LICENSE)). Le licenze del software incluso sono
mostrate in «Altre opzioni» → «Informazioni sulle licenze» dell'interfaccia e nel file `THIRD-PARTY-LICENSES.txt` del download.

Ogni modello vocale ha condizioni d'uso stabilite dal suo autore. Rispettarle quando si usa un modello e quando si pubblica
audio convertito. Non usare la voce di un'altra persona senza il suo consenso per impersonarla o per trarre in inganno altre persone.

## Supporto

Per sostenere lo sviluppo: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
