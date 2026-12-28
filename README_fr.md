# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

Un changeur de voix en temps réel qui utilise l'IA. Il fonctionne avec son propre moteur d'inférence, sans Python ni PyTorch, et
chaque téléchargement pèse environ 10 MB. Il fonctionne avec le seul CPU, et un GPU réduit la latence.

La v3 est une réécriture. Elle n'est pas compatible avec les paramètres, les données ni l'API de la v2 et des versions antérieures.

## Fonctionnalités

- Convertir votre microphone en temps réel et envoyer le résultat vers des haut-parleurs ou un périphérique audio virtuel
- Enregistrer plusieurs modèles de voix et passer de l'un à l'autre (la hauteur et les autres paramètres sont enregistrés par modèle)
- Recherche par index (rapproche le timbre des données d'entraînement) et protection des sons non voisés
- Utilisation depuis un navigateur sur un autre PC ou un téléphone (convertit avec le microphone et les haut-parleurs de ce navigateur)
- Pilotage depuis d'autres applications via une API REST et WebSocket
- Téléchargement de modèles de voix d'exemple depuis l'interface
- 14 langues, thèmes clair et sombre

### Modèles pris en charge

| Élément | Prise en charge |
|---|---|
| Version de RVC | v2 (la v1 n'est pas prise en charge) |
| F0 (hauteur) | avec / sans |
| Fréquence d'échantillonnage | 32 kHz / 40 kHz / 48 kHz |
| Extracteur de caractéristiques | le `hubert_base` officiel de RVC (ContentVec) |
| Estimateur de hauteur | AstraF0 (par défaut), RMVPE |
| Index | faiss IVF Flat (le fichier `.index` écrit par RVC) |

Les modèles entraînés avec Applio dont l'extracteur de caractéristiques est le HuBERT chinois, japonais ou coréen, SPIN ou SPIN v2 peuvent aussi être utilisés (le fichier nécessaire, d'environ 360 Mo, est téléchargé lorsque vous sélectionnez un tel modèle). Les modèles RefineGAN d'Applio (24 kHz / 32 kHz) peuvent aussi être utilisés.

### Plateformes et backends

| OS | Backends | Configuration requise |
|---|---|---|
| Windows 10 / 11 (x64) | CPU, DirectML | AVX2. DirectML nécessite un GPU compatible Direct3D 12 (tout fabricant) |
| macOS 14 ou ultérieur | Metal | Puce Apple |
| Linux (x86-64) | CPU, TensorRT, ROCm | AVX2, glibc 2.39 ou ultérieur, ALSA. TensorRT nécessite un GPU NVIDIA et son pilote. ROCm nécessite un GPU AMD et ROCm (expérimental) |

La fenêtre nécessite le runtime WebView2 sous Windows (inclus dans Windows 11) et WebKitGTK 4.1 sous Linux.
Aucun des deux n'est nécessaire si vous démarrez uniquement le serveur et utilisez un navigateur.

## Vitesse de conversion (comparée à la v1)

Temps d'une conversion (blocs de 80 ms, RMVPE pour F0, sans index). Les chiffres sont des médianes, avec le 99e centile entre parenthèses.
Les deux versions ont tourné sur la même machine avec le même modèle (v2, 40 kHz, avec F0). La v1 est la dernière version de la série 1.5.3.

![Temps de conversion de la v1 et de la v3](src/docs/speed-v1-v3.en.svg)

| Machine | Configuration | v1 | v3 | Accélération |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (limité à 4 cœurs) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA, fp16 | 8.2 ms (9.6) — TensorRT, fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX, DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

Lorsque le temps de conversion dépasse la durée de bloc (ici 80 ms), la conversion ne peut pas suivre le temps réel. La v1 sur CPU et
sur Mac dépasse 80 ms.

Ce temps est celui du traitement d'un bloc (il comprend l'extraction des caractéristiques par HuBERT, l'extraction de
F0, la synthèse, le fondu enchaîné et la conversion de fréquence d'échantillonnage). Ce n'est pas le délai avant
d'entendre la voix convertie (la latence). La latence est ce temps plus les éléments suivants.

- Attente du remplissage d'un bloc : de 0 à la durée de bloc (ici de 0 à 80 ms ; le début d'un bloc attend le plus
  longtemps)
- Retenue de la fin de la sortie, qui n'est définitive qu'après le fondu enchaîné avec le bloc suivant : durée du fondu
  enchaîné plus celle de SOLA (60 ms par défaut)
- Délai de la conversion de fréquence d'échantillonnage (environ 6 ms avec une entrée et une sortie à 48 kHz)
- Tampons des périphériques audio et, par le réseau, temps de transmission

- La v1 a été exécutée à partir des exécutables distribués sous Windows et Mac, et à partir des sources sous Linux. Sous Windows, le
  modèle de la v1 a été exporté en ONNX avec la fonction d'export de la v1 (le .pth tel quel tourne sur CPU en 161.9 ms).
- Le temps de la v1 est l'aller-retour de son point d'accès HTTP de conversion, moins l'aller-retour sans conversion. Le temps de la v3
  est mesuré par le serveur lui-même.
- Chaque condition a été mesurée une fois pendant 30 secondes. Sous Linux, la v3 avec TensorRT fp32 prend 21.1 ms (21.8).
- Les temps dépendent de la machine, du modèle et des paramètres.

### Taille du téléchargement

Taille du fichier que vous téléchargez. Pour la v1, il s'agit des paquets utilisés pour la mesure ci-dessus.

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (pas de paquet ; exécution à partir des sources) | 8.4 MB |

Les deux versions téléchargent en outre, au premier démarrage, les modèles partagés nécessaires à la conversion (environ 190 MB pour la v3).

## Utilisation

### 1. Télécharger et démarrer

Récupérez le téléchargement correspondant à votre OS depuis [Releases](https://github.com/w-okada/voice-changer/releases) et extrayez-le.

| OS | Avec une fenêtre | Serveur seul |
|---|---|---|
| Windows | double-cliquez sur `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | double-cliquez sur `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

Si vous démarrez uniquement le serveur, ouvrez `http://127.0.0.1:18888/` dans un navigateur. Si le port 18888 est déjà utilisé, le serveur
prend le port libre suivant ; l'adresse est affichée au démarrage.

L'application n'est pas signée.

C'est pourquoi le navigateur, Windows ou un antivirus peuvent afficher un avertissement lors du téléchargement ou du démarrage,
et certains antivirus peuvent la signaler à tort. Les fichiers publiés sont construits par GitHub Actions à partir du code source de ce dépôt.

- Windows : si SmartScreen affiche un avertissement, choisissez « Informations complémentaires » → « Exécuter quand même ».
- macOS : la première fois, faites un clic droit sur `VCClient.app` → « Ouvrir ». Si elle ne s'ouvre toujours pas, exécutez
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. Premier démarrage

Les modèles partagés nécessaires à la conversion (HuBERT et AstraF0, environ 190 MB au total) sont téléchargés depuis Hugging Face et GitHub
au premier démarrage. La progression est affichée à l'écran.

Aucun modèle de voix n'est inclus. Préparez-en un de l'une des deux façons suivantes :

- **Importer un modèle** : enregistrez un fichier `.pth` RVC v2. Vous pouvez y joindre un fichier `.index` et une image d'icône.
- **Obtenir des exemples** : choisissez des modèles de voix d'exemple à télécharger. Chacun a ses conditions d'utilisation ; lisez-les
  avant d'utiliser la voix.

### 3. Convertir

1. Sélectionnez un modèle de voix en appuyant sur sa vignette.
2. Choisissez le microphone et les haut-parleurs dans « Paramètres audio » de la carte « Entrée / sortie ».
3. Appuyez sur « Démarrer ».

| Paramètre | Signification |
|---|---|
| Décalage de hauteur | Monte ou descend la voix par demi-tons |
| Taux d'index | Force avec laquelle le timbre est rapproché des données d'entraînement. 0 désactive la recherche |
| Protection | Force avec laquelle les sons non voisés (consonnes, souffle) sont préservés de la recherche. 0.5 la désactive |
| Qualité | Règle ensemble la durée de bloc, la durée de contexte et la plage de recherche du raccord. Une meilleure qualité ajoute du délai |
| Durée de bloc | La durée convertie en une fois. Plus elle est courte, plus le délai diminue et plus la charge augmente |
| Durée de contexte | La quantité d'audio précédent prise en compte par la conversion. Plus elle est longue, plus c'est stable et coûteux |

Les paramètres propres au modèle sont enregistrés dans le modèle sélectionné lorsque vous les modifiez. La conversion suit sans coupure
tant que le temps de traitement indiqué dans « Performances » reste inférieur à la durée de bloc.

### Utiliser un GPU

Choisissez le backend dans « Plus d'options » → « Paramètres avancés ». Seuls les backends pris en charge par le téléchargement sont listés.

- **Windows (DirectML)** et **macOS (Metal)** ne nécessitent aucune configuration supplémentaire.
- **DirectML sous Windows 10** nécessite une version plus récente de `DirectML.dll`, à ajouter vous-même. Celle fournie avec Windows 10 est trop ancienne,
  et le démarrage de la conversion échoue avec `DMLCreateDevice1 failed`. Ouvrez [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) sur NuGet, cliquez sur
  « Download package », renommez le fichier `.nupkg` téléchargé en `.zip`, extrayez-le et copiez `bin\x64-win\DirectML.dll` dans le dossier
  qui contient `vcclient-server.exe`. Un Windows 11 qui n'a pas été mis à jour depuis longtemps fournit lui aussi une `DirectML.dll` trop ancienne et nécessite les mêmes étapes (l'erreur est `the DirectML.dll of this Windows is too old` ; jusqu'à la version 3.0.2, `CreateOperator(DML type 157, …) failed`). Ce n'est pas nécessaire sous un Windows 11 à jour.
- **Linux (TensorRT)** nécessite le pilote NVIDIA ainsi que les bibliothèques d'exécution NVIDIA TensorRT-RTX et CUDA, qui ne sont
  pas incluses dans le téléchargement. Appuyez sur le bouton de téléchargement dans la section backend des « Paramètres avancés » pour
  les récupérer depuis la distribution de NVIDIA et les stocker dans le dossier de données (environ 90 MB à télécharger, environ 210 MB
  sur le disque). En les téléchargeant, vous acceptez les licences de NVIDIA ; les liens vers les licences se trouvent à côté du bouton.
  De plus, le téléchargement pour Linux n'inclut pas le plugin TensorRT (`librvcn_trt.so`). Sans lui, TensorRT
  n'apparaît pas parmi les backends. Pour utiliser TensorRT, compilez le plugin comme indiqué dans
  [Plugin TensorRT pour Linux](#plugin-tensorrt-pour-linux) et placez-le dans le dossier du téléchargement.
- **Linux (ROCm, pour les GPU AMD ; expérimental)** nécessite ROCm d'AMD (l'environnement d'exécution HIP), à installer vous-même. La
  bibliothèque est recherchée, dans cet ordre, dans le chemin de recherche des bibliothèques, dans `$ROCM_PATH/lib` et dans `/opt/rocm/lib` ;
  si elle est trouvée, rocm apparaît parmi les backends. Il n'y a pas de compilation par modèle, le démarrage prend donc quelques secondes.
  Le calcul se fait en fp32, quel que soit le réglage de précision. Testé uniquement sur une Radeon RX 7900 XTX (Ubuntu 24.04 sous WSL2,
  ROCm 10.0.0). Dans le même environnement, ROCm 10.1 et 10.2 se sont bloqués lors du transfert vers le GPU.

La modification d'un paramètre reconstruit le moteur pour le GPU, ce qui peut prendre quelques secondes.

### Utilisation depuis un navigateur sur un autre appareil

Réglez le mode de la carte « Entrée / sortie » sur « Réseau » pour convertir avec le microphone et les haut-parleurs du navigateur
qui affiche l'interface. Pour l'ouvrir depuis un autre appareil, démarrez le serveur comme suit et ouvrez
`https://<adresse IP de ce PC>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

Un navigateur a besoin de HTTPS pour utiliser le microphone. Le certificat est auto-signé, le navigateur affiche donc un avertissement.
Sur un réseau auquel vous ne faites pas confiance, ajoutez une phrase secrète avec `--token`.

## Emplacement des données

| OS | Emplacement |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

Il contient les modèles, les paramètres, les modèles partagés, les caches GPU et les journaux. Utilisez `--data-dir` pour changer d'emplacement.
« Plus d'options » → « Gestion des données » affiche l'espace utilisé et permet de réinitialiser les données.

## API

Tout ce que fait l'interface est disponible via l'API REST, et l'audio peut être envoyé et reçu par WebSocket.

- Référence REST / WebSocket : [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- API C du moteur de conversion (API cœur) : [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- Options du serveur : `vcclient-server --help`, [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## Organisation

| Dossier | Contenu |
|---|---|
| `src/engines/rvc` | Moteur d'inférence (C++) : CPU (AVX2 / NEON), DirectML, TensorRT, ROCm, Metal |
| `src/crates/rvcn` | Wrapper Rust du moteur |
| `src/apps/server-core` | Gestion des modèles, paramètres, routage audio, thread de conversion |
| `src/apps/vcclient-server` | Serveur REST + WebSocket |
| `src/apps/gui` | Interface (TypeScript + React) et fenêtre (Tauri) |

Les instructions de compilation se trouvent dans le README de chaque dossier.

## Compilation

Les téléchargements sont produits avec les scripts de `tools/package/`. Le résultat est écrit dans `dist-package/`.

| OS | Script | Où compiler |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (compilation croisée avec llvm-mingw) |
| macOS (puce Apple) | `tools/package/package_macos.sh` | Mac |

Les outils nécessaires à chaque script sont indiqués au début du script.

GitHub Actions (`.github/workflows/build.yml`) produit les trois téléchargements avec les mêmes scripts. Pousser un tag
qui commence par `v` les produit et les joint à un brouillon de release. Le workflow peut aussi se lancer manuellement ;
il se contente alors de les produire, et ne joint les téléchargements à un brouillon de release que si vous saisissez un
tag de release.

### Plugin TensorRT pour Linux

Pour utiliser TensorRT sous Linux, le plugin `librvcn_trt.so` doit se trouver dans le même dossier que
`vcclient-server`. Sa compilation nécessite le SDK de NVIDIA ; GitHub Actions ne le compile donc pas. Compilez-le comme
suit.

1. Préparez les éléments suivants.
   - clang++ 18
   - Le SDK TensorRT for RTX 1.7.1 (pour CUDA 12.9). Récupérez-le sur le site développeur de NVIDIA après avoir accepté
     la licence.
   - L'archive du runtime CUDA 12.9 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`), l'une des archives
     redistribuables publiées par NVIDIA.
2. Compilez.

   ```sh
   TENSORRT_RTX_ROOT=<dossier où TensorRT-RTX-1.7.1.116 a été extrait> \
   CUDA_PATH=<dossier où l'archive cuda_cudart a été extraite> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<dossier de sortie> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. Placez `<dossier de sortie>/librvcn_trt.so` dans le dossier où vous avez extrait le téléchargement (à côté de
   `vcclient-server`).

Exécuter `tools/package/package_linux.sh` avec les mêmes `TENSORRT_RTX_ROOT` et `CUDA_PATH` produit un téléchargement
qui inclut le plugin (`VCCLIENT_SKIP_TRT=1` exclut le plugin).

Une fois le plugin en place, récupérez depuis l'interface les bibliothèques NVIDIA nécessaires à l'exécution, comme
indiqué dans [Utiliser un GPU](#utiliser-un-gpu).

## Licence

Ce logiciel est publié sous licence MIT ([LICENSE](LICENSE)). Les licences des logiciels intégrés sont
affichées dans « Plus d'options » → « Informations de licence » de l'interface et dans le fichier `THIRD-PARTY-LICENSES.txt` du téléchargement.

Chaque modèle de voix a des conditions d'utilisation fixées par son auteur. Respectez-les lorsque vous utilisez un modèle et lorsque vous
publiez de l'audio converti. N'utilisez pas la voix d'une autre personne sans son consentement pour vous faire passer pour elle ou pour
tromper autrui.

## Soutien

Si vous souhaitez soutenir le développement : [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
