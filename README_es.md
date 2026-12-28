# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Un cambiador de voz en tiempo real que usa IA. Funciona con un motor de inferencia propio, sin Python ni PyTorch, y
cada descarga ocupa unos 10 MB. Funciona solo con CPU, y con una GPU la latencia es menor.

v3 es una reescritura. No es compatible con los ajustes, los datos ni la API de v2 y versiones anteriores.

## Funciones

- Convertir la voz del micrófono en tiempo real y enviar el resultado a los altavoces o a un dispositivo de audio virtual
- Registrar varios modelos de voz y cambiar entre ellos (el tono y los demás ajustes se guardan por modelo)
- Búsqueda con índice (acerca el timbre a los datos de entrenamiento) y protección de los sonidos sordos
- Usarlo desde el navegador de otro PC o de un teléfono (convierte con el micrófono y los altavoces de ese navegador)
- Controlarlo desde otras aplicaciones mediante una API REST y WebSocket
- Descargar modelos de voz de ejemplo desde la pantalla
- 14 idiomas, temas claro y oscuro

### Modelos compatibles

| Elemento | Compatibilidad |
|---|---|
| Versión de RVC | v2 (v1 no es compatible) |
| F0 (tono) | con / sin |
| Frecuencia de muestreo | 32 kHz / 40 kHz / 48 kHz |
| Extractor de características | el `hubert_base` oficial de RVC (ContentVec) |
| Estimador de tono | AstraF0 (predeterminado), RMVPE |
| Índice | faiss IVF Flat (el archivo `.index` que genera RVC) |

También se pueden usar los modelos entrenados con Applio que usan como extractor de características el HuBERT chino, japonés o coreano, SPIN o SPIN v2 (el archivo que necesitan, de unos 360 MB, se descarga al seleccionar un modelo de este tipo). Los modelos RefineGAN de Applio (24 kHz / 32 kHz) también se pueden usar.

### Plataformas y backends

| OS | Backends | Requisitos |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML necesita una GPU compatible con Direct3D 12 (de cualquier fabricante) |
| macOS 14 o posterior | Metal | Apple silicon |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 o posterior, ALSA. TensorRT necesita una GPU y un controlador de NVIDIA. ROCm necesita una GPU de AMD y ROCm (experimental) |

La ventana necesita el runtime de WebView2 en Windows (incluido en Windows 11) y WebKitGTK 4.1 en Linux.
Ninguno de los dos hace falta si solo se inicia el servidor y se usa un navegador.

## Velocidad de conversión (comparada con v1)

Tiempo de una conversión (bloques de 80 ms, RMVPE para F0, sin índice). Las cifras son medianas, con el percentil 99 entre paréntesis.
Ambas versiones se ejecutaron en el mismo equipo y con el mismo modelo (v2, 40 kHz, con F0). v1 es la última versión de la serie 1.5.3.

![Tiempo de conversión de v1 y v3](src/docs/speed-v1-v3.en.svg)

| Equipo | Configuración | v1 | v3 | Aceleración |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (fijado a 4 núcleos) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Cuando el tiempo de conversión supera la duración del bloque (aquí, 80 ms), la conversión no puede seguir el ritmo del tiempo real.
v1 supera los 80 ms en la CPU y en el Mac.

Este es el tiempo de procesamiento de un bloque (incluye la extracción de características con HuBERT, la extracción de
F0, la síntesis, el fundido cruzado y la conversión de frecuencia de muestreo). No es el retardo con el que se oye la
voz convertida (la latencia). La latencia es este tiempo más lo siguiente.

- Espera a que se llene un bloque: de 0 a la duración del bloque (aquí, de 0 a 80 ms; el principio del bloque es lo que
  más espera)
- Retención del final de la salida, que no es definitivo hasta que se funde con el bloque siguiente: la longitud del
  fundido cruzado más la de SOLA (60 ms de forma predeterminada)
- Retardo de la conversión de frecuencia de muestreo (unos 6 ms con entrada y salida a 48 kHz)
- Búferes de los dispositivos de audio y, a través de una red, el tiempo de transmisión

- v1 se ejecutó con los ejecutables distribuidos en Windows y Mac, y desde el código fuente en Linux. En Windows, el modelo de v1 se
  exportó a ONNX con la función de exportación del propio v1 (el .pth tal cual tarda 161.9 ms en la CPU).
- El tiempo de v1 es el tiempo de ida y vuelta de su endpoint HTTP de conversión menos el de ida y vuelta sin conversión. El tiempo
  de v3 lo mide el propio servidor.
- Cada condición se midió una vez durante 30 segundos. En Linux, v3 con TensorRT fp32 tarda 21.1 ms (21.8).
- Los tiempos dependen del equipo, del modelo y de los ajustes.

### Tamaño de la descarga

Tamaño del archivo que se descarga. Para v1, son los paquetes usados en la medición anterior.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (sin paquete; se ejecuta desde el código fuente) | 8.4 MB |

Además, ambas versiones descargan en el primer inicio los modelos compartidos necesarios para la conversión (unos 190 MB en v3).

## Uso

### 1. Descargar e iniciar

Obtén la descarga para tu OS en [Releases](https://github.com/w-okada/voice-changer/releases) y extráela.

| OS | Con ventana | Solo servidor |
|---|---|---|
| Windows | doble clic en `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | doble clic en `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Si solo inicias el servidor, abre `http://127.0.0.1:18888/` en un navegador. Si el puerto 18888 está en uso, el servidor
usa el siguiente puerto libre; la dirección se muestra al iniciarse.

La aplicación no tiene firma de código.

Por eso, el navegador, Windows o el antivirus pueden mostrar una advertencia al descargarla o iniciarla,
y algunos antivirus pueden detectarla por error. Los archivos publicados se compilan con GitHub Actions a partir del código fuente de este repositorio.

- Windows: si SmartScreen muestra una advertencia, elige «Más información» → «Ejecutar de todas formas».
- macOS: la primera vez, haz clic derecho en `VCClient.app` → «Abrir». Si aun así no se abre, ejecuta
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. Primer inicio

Los modelos compartidos necesarios para la conversión (HuBERT y AstraF0, unos 190 MB en total) se descargan de Hugging Face y GitHub
en el primer inicio. El progreso se muestra en la pantalla.

No se incluye ningún modelo de voz. Prepara uno de alguna de estas dos formas:

- **Subir modelo**: registra un archivo `.pth` de RVC v2. Puedes añadir con él un archivo `.index` y una imagen de icono.
- **Obtener ejemplos**: elige modelos de voz de ejemplo para descargar. Cada uno tiene condiciones de uso; léelas antes de usar la voz.

### 3. Convertir

1. Selecciona un modelo de voz pulsando su mosaico.
2. Elige el micrófono y los altavoces en «Ajustes de audio» de la tarjeta «Entrada / salida».
3. Pulsa «Iniciar».

| Ajuste | Significado |
|---|---|
| Cambio de tono | Sube o baja la voz en semitonos |
| Proporción de índice | Con qué intensidad se acerca el timbre a los datos de entrenamiento. 0 desactiva la búsqueda |
| Protección | Con qué intensidad se protegen de la búsqueda los sonidos sordos (consonantes, respiración). 0.5 la desactiva |
| Calidad | Ajusta a la vez la duración del bloque, la del contexto y el rango de búsqueda de la unión. Más calidad añade retardo |
| Duración del bloque | La duración que se convierte cada vez. Más corta significa menos retardo y más carga |
| Duración del contexto | Cuánto audio anterior tiene en cuenta la conversión. Más larga es más estable y cuesta más |

Los ajustes por modelo se guardan en el modelo seleccionado cuando los cambias. La conversión sigue el ritmo sin cortes
mientras el tiempo de procesamiento de «Rendimiento» se mantenga por debajo de la duración del bloque.

### Usar una GPU

Elige el backend en «Más opciones» → «Ajustes avanzados». Solo aparecen los backends que admite la descarga.

- **Windows (DirectML)** y **macOS (Metal)** no necesitan ninguna preparación adicional.
- **DirectML en Windows 10** necesita una `DirectML.dll` más reciente, que debes añadir tú mismo. La que incluye Windows 10 es demasiado antigua,
  y al iniciar la conversión falla con `DMLCreateDevice1 failed`. Abre [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) en NuGet, haz clic en
  «Download package», cambia la extensión del archivo `.nupkg` descargado a `.zip`, extráelo y copia `bin\x64-win\DirectML.dll` en la carpeta
  que contiene `vcclient-server.exe`. Un Windows 11 que lleva mucho tiempo sin actualizarse también incluye una `DirectML.dll` demasiado antigua y necesita los mismos pasos (el error es `the DirectML.dll of this Windows is too old`; hasta la 3.0.2 es `CreateOperator(DML type 157, …) failed`). En un Windows 11 actualizado no hace falta.
- **Linux (TensorRT)** necesita el controlador de NVIDIA y las bibliotecas de runtime NVIDIA TensorRT-RTX y CUDA, que
  no se incluyen en la descarga. Pulsa el botón de descarga en la sección del backend de «Ajustes avanzados» para obtenerlas
  de la distribución de NVIDIA y guardarlas en la carpeta de datos (unos 90 MB de descarga, unos 210 MB en disco).
  Al descargarlas aceptas las licencias de NVIDIA; los enlaces a las licencias están junto al botón.
  Además, la descarga para Linux no incluye el plugin de TensorRT (`librvcn_trt.so`). Sin él, TensorRT no aparece entre
  los backends. Para usar TensorRT, compila el plugin como se describe en
  [Plugin de TensorRT para Linux](#plugin-de-tensorrt-para-linux) y ponlo en la carpeta de la descarga.
- **Linux (ROCm, para GPU de AMD; experimental)** necesita ROCm de AMD (el runtime de HIP), que debes instalar tú mismo. La biblioteca se
  busca, por este orden, en la ruta de búsqueda de bibliotecas, en `$ROCM_PATH/lib` y en `/opt/rocm/lib`; si se encuentra, rocm aparece
  entre los backends. No hay compilación por modelo, así que arranca en unos segundos. Funciona en fp32 sea cual sea el ajuste de
  precisión. Solo se ha probado con una Radeon RX 7900 XTX (Ubuntu 24.04 en WSL2, ROCm 10.0.0). En el mismo entorno, ROCm 10.1 y 10.2
  se quedaron bloqueados al transferir datos a la GPU.

Al cambiar un ajuste se reconstruye el motor para la GPU, lo que puede tardar unos segundos.

### Usarlo desde el navegador de otro dispositivo

Pon el modo de la tarjeta «Entrada / salida» en «Red» para convertir con el micrófono y los altavoces del navegador
que muestra la pantalla. Para abrirla desde otro dispositivo, inicia el servidor como sigue y abre
`https://<dirección IP de este PC>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Un navegador necesita HTTPS para usar el micrófono. El certificado es autofirmado, así que el navegador muestra una advertencia.
En una red en la que no confíes, añade una contraseña con `--token`.

## Dónde se guardan los datos

| OS | Ubicación |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Contiene los modelos, los ajustes, los modelos compartidos, las cachés de GPU y los registros. Usa `--data-dir` para cambiar
la ubicación. «Más opciones» → «Gestión de datos» muestra el espacio usado y permite restablecer los datos.

## API

Todo lo que hace la pantalla está disponible a través de la API REST, y el audio se puede enviar y recibir por WebSocket.

- Referencia de REST / WebSocket: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- API en C del motor de conversión (API del núcleo): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Opciones del servidor: `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/engines/rvc` | Motor de inferencia (C++): CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Wrapper en Rust del motor |
| `src/apps/server-core` | Almacén de modelos, ajustes, enrutamiento de audio, hilo de conversión |
| `src/apps/vcclient-server` | Servidor REST + WebSocket |
| `src/apps/gui` | Pantalla (TypeScript + React) y ventana (Tauri) |

Las instrucciones de compilación están en el README de cada carpeta.

## Compilación

Las descargas se generan con los scripts de `tools/package/`. El resultado se guarda en `dist-package/`.

| OS | Script | Dónde compilar |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (compilación cruzada con llvm-mingw) |
| macOS (Apple silicon) | `tools/package/package_macos.sh` | Mac |

Las herramientas que necesita cada script se indican al principio del script.

GitHub Actions (`.github/workflows/build.yml`) genera las tres descargas con los mismos scripts. Al hacer push de una
etiqueta que empieza por `v`, las genera y las adjunta a un borrador de release. El workflow también se puede iniciar
manualmente; en ese caso solo las genera, y adjunta las descargas a un borrador de release solo si introduces una
etiqueta de release.

### Plugin de TensorRT para Linux

Para usar TensorRT en Linux, el plugin `librvcn_trt.so` debe estar en la misma carpeta que `vcclient-server`. Compilarlo
requiere el SDK de NVIDIA, por lo que GitHub Actions no lo compila. Compílalo así.

1. Prepara lo siguiente.
   - clang++ 18
   - El SDK TensorRT for RTX 1.7.1 (para CUDA 12.9). Obtenlo en el sitio para desarrolladores de NVIDIA tras aceptar la
     licencia.
   - El archivo del runtime de CUDA 12.9 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), uno de los archivos
     redistribuibles que publica NVIDIA.
2. Compila.

   ```sh
   TENSORRT_RTX_ROOT=<carpeta donde se extrajo TensorRT-RTX-1.7.1.116> \
   CUDA_PATH=<carpeta donde se extrajo el archivo cuda_cudart> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<carpeta de salida> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Pon `<carpeta de salida>/librvcn_trt.so` en la carpeta donde extrajiste la descarga (junto a `vcclient-server`).

Al ejecutar `tools/package/package_linux.sh` con los mismos `TENSORRT_RTX_ROOT` y `CUDA_PATH` se genera una descarga que
incluye el plugin (`VCCLIENT_SKIP_TRT=1` lo deja fuera).

Con el plugin en su sitio, obtén desde la pantalla las bibliotecas de NVIDIA necesarias en tiempo de ejecución, como se
describe en [Usar una GPU](#usar-una-gpu).

## Licencia

Este software se publica bajo la licencia MIT ([LICENSE](LICENSE)). Las licencias del software incluido se
muestran en «Más opciones» → «Información de licencias» en la pantalla y en `THIRD-PARTY-LICENSES.txt` de la descarga.

Cada modelo de voz tiene condiciones de uso establecidas por su autor. Respétalas cuando uses un modelo y cuando publiques
audio convertido. No uses la voz de otra persona sin su consentimiento para suplantarla ni para engañar a otros.

## Apoyo

Si quieres apoyar el desarrollo: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
