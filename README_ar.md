# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

مغيّر صوت يعمل في الوقت الفعلي ويستخدم الذكاء الاصطناعي. يعمل بمحرك استدلال خاص به دون Python أو PyTorch،
وحجم كل حزمة تنزيل نحو 10 MB. يعمل على CPU وحده، ومع GPU يقلّ التأخير.

الإصدار v3 أُعيدت كتابته من جديد. وهو غير متوافق مع إعدادات v2 وما قبله ولا مع بياناته ولا مع API الخاص به.

## الميزات

- تحويل صوت الميكروفون في الوقت الفعلي وإرسال الناتج إلى السماعات أو إلى جهاز صوت افتراضي
- تسجيل عدة نماذج صوت والتبديل بينها (تُحفظ طبقة الصوت وسائر الإعدادات لكل نموذج على حدة)
- البحث في الفهرس (يقرّب طابع الصوت من بيانات التدريب) وحماية الأصوات المهموسة
- الاستخدام من متصفح على حاسوب آخر أو هاتف (يجري التحويل بميكروفون ذلك المتصفح وسماعاته)
- التحكم فيه من تطبيقات أخرى عبر API من نوع REST و WebSocket
- تنزيل نماذج صوتية تجريبية من الشاشة
- 14 لغة، وسمتان فاتحة وداكنة

### النماذج المدعومة

| البند | الدعم |
|---|---|
| إصدار RVC | v2 (v1 غير مدعوم) |
| F0 (طبقة الصوت) | مع / بلا |
| معدل العينات | 32 kHz / 40 kHz / 48 kHz |
| مستخرج السمات | `hubert_base` الرسمي لـ RVC (ContentVec) |
| مقدّر طبقة الصوت | AstraF0 (الافتراضي), RMVPE |
| الفهرس | faiss IVF Flat (ملف `.index` الذي يكتبه RVC) |

يمكن أيضًا استخدام النماذج المدرَّبة في Applio بمستخرج سمات من HuBERT الصيني أو الياباني أو الكوري أو SPIN أو SPIN v2 (يُنزَّل الملف اللازم، نحو 360 ميغابايت، عند اختيار نموذج من هذا النوع). يمكن أيضًا استخدام نماذج RefineGAN من Applio (24 كيلوهرتز / 32 كيلوهرتز).

### المنصات والواجهات الخلفية

| نظام التشغيل | الواجهات الخلفية | المتطلبات |
|---|---|---|
| Windows 10 / 11 (x64) | CPU، DirectML | AVX2. يحتاج DirectML إلى GPU يدعم Direct3D 12 (من أي مصنّع) |
| macOS 14 أو أحدث | Metal | Apple silicon |
| Linux (x86-64) | CPU، TensorRT، ROCm | AVX2، glibc 2.39 أو أحدث، ALSA. يحتاج TensorRT إلى GPU من NVIDIA وبرنامج تشغيله. يحتاج ROCm إلى GPU من AMD وإلى ROCm (تجريبي) |

تحتاج النافذة إلى WebView2 runtime على Windows (مضمَّن في Windows 11) وإلى WebKitGTK 4.1 على Linux.
ولا حاجة إلى أي منهما عند تشغيل الخادم فقط واستخدام متصفح.

## سرعة التحويل (مقارنةً بـ v1)

الزمن اللازم لتحويل واحد (مقاطع بطول 80 ms، RMVPE لاستخراج F0، بلا فهرس). الأرقام هي الوسيط، وبين القوسين المئين 99.
شُغّل الإصداران على الجهاز نفسه وبالنموذج نفسه (v2، 40 kHz، مع F0). v1 هو آخر إصدار من سلسلة 1.5.3.

![زمن التحويل في v1 و v3](src/docs/speed-v1-v3.en.svg)

| الجهاز | التهيئة | v1 | v3 | التسريع |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (مثبَّت على 4 أنوية) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA، fp16 | 8.2 ms (9.6) — TensorRT، fp16 | 4.3x |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5x |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX، DirectML | 11.2 ms (12.4) — DirectML | 4.9x |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7x |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9x |

إذا تجاوز زمن التحويل طول المقطع (80 ms هنا)، لم يستطع التحويل مواكبة الوقت الفعلي. يتجاوز v1 على CPU وعلى Mac
حدّ 80 ms.

هذا هو الزمن اللازم لمعالجة مقطع واحد (يشمل استخراج الخصائص بـ HuBERT، واستخراج F0، وتوليف الصوت، والتلاشي المتقاطع،
وتحويل معدل العينات). وليس هو التأخير الذي يُسمع به الصوت المحوَّل. التأخير هو هذا الزمن مضافًا إليه ما يلي.

- انتظار امتلاء المقطع: من 0 إلى طول المقطع (من 0 إلى 80 ms هنا؛ بداية المقطع تنتظر أطول مدة)
- حجز نهاية الإخراج، التي لا تصبح نهائية إلا بعد تلاشيها المتقاطع مع المقطع التالي: طول التلاشي المتقاطع مضافًا إليه طول
  SOLA (60 ms افتراضيًا)
- تأخير تحويل معدل العينات (نحو 6 ms مع إدخال وإخراج بتردد 48 kHz)
- المخازن المؤقتة لأجهزة الصوت، وزمن الإرسال عند المرور عبر الشبكة

- شُغّل v1 من الملفات التنفيذية الموزَّعة على Windows و Mac، ومن المصدر على Linux. على Windows، صُدّر نموذج v1 إلى ONNX
  بوظيفة التصدير الخاصة بـ v1 (ملف .pth كما هو يعمل على CPU في 161.9 ms).
- زمن v1 هو زمن الذهاب والإياب لنقطة التحويل عبر HTTP مطروحًا منه زمن الذهاب والإياب دون تحويل. أما زمن v3 فيقيسه
  الخادم نفسه.
- قيست كل حالة مرة واحدة لمدة 30 ثانية. على Linux، يستغرق v3 مع TensorRT fp32 مدة 21.1 ms (21.8).
- تختلف الأزمنة باختلاف الجهاز والنموذج والإعدادات.

### حجم التنزيل

حجم الملف الذي تنزّله. بالنسبة إلى v1، هذه هي الحزم المستخدمة في القياس أعلاه.

| نظام التشغيل | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (لا توجد حزمة؛ يُشغَّل من المصدر) | 8.4 MB |

ينزّل الإصداران كذلك النماذج المشتركة اللازمة للتحويل عند أول تشغيل (نحو 190 MB في v3).

## الاستخدام

### 1. التنزيل والتشغيل

نزّل الحزمة المناسبة لنظام تشغيلك من [Releases](https://github.com/w-okada/voice-changer/releases) واستخرجها.

| نظام التشغيل | مع نافذة | الخادم فقط |
|---|---|---|
| Windows | انقر نقرًا مزدوجًا على `vcclient-app.exe` | `vcclient-server.exe` |
| macOS | انقر نقرًا مزدوجًا على `VCClient.app` | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

عند تشغيل الخادم فقط، افتح `http://127.0.0.1:18888/` في متصفح. إذا كان المنفذ 18888 مستخدَمًا، يأخذ الخادم
المنفذ الشاغر التالي؛ ويُعرض العنوان عند بدء التشغيل.

التطبيق غير موقَّع برمجيًا.

لذلك قد يعرض المتصفح أو Windows أو برنامج مكافحة الفيروسات تحذيرًا عند التنزيل أو التشغيل،
وقد تكتشفه بعض برامج مكافحة الفيروسات عن طريق الخطأ. الملفات المنشورة تُبنى بواسطة GitHub Actions من الشيفرة المصدرية في هذا المستودع.

- Windows: إذا عرض SmartScreen تحذيرًا، اختر «مزيد من المعلومات» ← «التشغيل على أي حال».
- macOS: في المرة الأولى، انقر بالزر الأيمن على `VCClient.app` ← «فتح». إذا لم يُفتح بعد ذلك، نفّذ
  `xattr -dr com.apple.quarantine VCClient.app`.

### 2. أول تشغيل

تُنزَّل النماذج المشتركة اللازمة للتحويل (HuBERT و AstraF0، نحو 190 MB إجمالًا) من Hugging Face و GitHub
عند أول تشغيل. ويُعرض التقدّم على الشاشة.

لا يتضمن التطبيق أي نموذج صوت. جهّز نموذجًا بإحدى الطريقتين:

- **رفع نموذج**: سجّل ملف `.pth` من RVC v2. يمكنك أن تضيف معه ملف `.index` وصورة أيقونة.
- **تنزيل نماذج تجريبية**: اختر نماذج صوتية تجريبية لتنزيلها. لكل نموذج شروط استخدام؛ اقرأها قبل استخدام الصوت.

### 3. التحويل

1. اختر نموذج صوت بالضغط على مربّعه.
2. اختر الميكروفون والسماعات في «إعدادات الصوت» ضمن بطاقة «الإدخال / الإخراج».
3. اضغط «بدء».

| الإعداد | المعنى |
|---|---|
| إزاحة طبقة الصوت | ترفع الصوت أو تخفضه بأنصاف النغمات |
| نسبة الفهرس | مدى تقريب طابع الصوت من بيانات التدريب. القيمة 0 توقف البحث |
| الحماية | مدى حماية الأصوات المهموسة (الحروف الساكنة، النَّفَس) من تأثير البحث. القيمة 0.5 تعطّلها |
| الجودة | تضبط معًا طول المقطع وطول السياق ونطاق البحث عن موضع الوصل. الجودة الأعلى تزيد التأخير |
| طول المقطع | الطول الذي يُحوَّل في المرة الواحدة. كلما قصر قلّ التأخير وزاد الحمل |
| طول السياق | مقدار الصوت السابق الذي يرجع إليه التحويل. كلما طال زاد الاستقرار وزاد الحمل |

إعدادات كل نموذج تُحفظ في النموذج المحدَّد عند تغييرها. يواكب التحويل دون تقطّع
ما دام زمن المعالجة في «الأداء» أقل من طول المقطع.

### استخدام GPU

اختر الواجهة الخلفية من «خيارات أخرى» ← «إعدادات متقدمة». لا تُعرض إلا الواجهات الخلفية التي تدعمها الحزمة المنزَّلة.

- **Windows (DirectML)** و **macOS (Metal)** لا يحتاجان إلى أي إعداد إضافي.
- **استخدام DirectML على Windows 10** يحتاج إلى ملف `DirectML.dll` أحدث تضيفه بنفسك. الملف المرفق مع Windows 10 قديم جدًا،
  ويفشل بدء التحويل بالخطأ `DMLCreateDevice1 failed`. افتح [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) على NuGet، وانقر على
  «Download package»، ثم غيّر امتداد ملف `.nupkg` الذي نزّلته إلى `.zip` واستخرجه، وانسخ `bin\x64-win\DirectML.dll` إلى المجلد
  الذي يحتوي على `vcclient-server.exe`. نظام Windows 11 الذي لم يُحدَّث منذ مدة طويلة يأتي أيضًا بملف `DirectML.dll` قديم ويحتاج إلى الخطوات نفسها (الخطأ هو `the DirectML.dll of this Windows is too old`، وحتى الإصدار 3.0.2 هو `CreateOperator(DML type 157, …) failed`). لا حاجة إلى ذلك على Windows 11 المحدَّث.
- **Linux (TensorRT)** يحتاج إلى برنامج تشغيل NVIDIA وإلى مكتبات التشغيل NVIDIA TensorRT-RTX و CUDA، وهي
  غير مضمَّنة في الحزمة. اضغط زر التنزيل في قسم الواجهة الخلفية من «إعدادات متقدمة» لتنزيلها
  من مصدر توزيع NVIDIA وحفظها في مجلد البيانات (نحو 90 MB للتنزيل، ونحو 210 MB على القرص).
  تنزيلها يعني أنك توافق على تراخيص NVIDIA؛ وروابط التراخيص بجوار الزر.
  كذلك لا تتضمن حزمة Linux إضافة TensorRT (`librvcn_trt.so`). من دونها لا يظهر TensorRT ضمن الواجهات الخلفية. لاستخدام
  TensorRT، ابنِ الإضافة كما هو موضَّح في [إضافة TensorRT لنظام Linux](#إضافة-tensorrt-لنظام-linux) وضعها في مجلد الحزمة.
- **Linux (ROCm، لوحدات GPU من AMD؛ تجريبي)** يحتاج إلى ROCm من AMD (بيئة تشغيل HIP) الذي تثبّته بنفسك. يُبحث عن المكتبة
  في مسار البحث عن المكتبات، ثم في `$ROCM_PATH/lib`، ثم في `/opt/rocm/lib`، وعند العثور عليها يظهر rocm ضمن الواجهات الخلفية.
  لا يوجد تجميع خاص بكل نموذج، لذا يبدأ خلال ثوانٍ. يعمل دائمًا بدقة fp32 مهما كان إعداد الدقة.
  لم يُختبر إلا على Radeon RX 7900 XTX (Ubuntu 24.04 على WSL2، و ROCm 10.0.0). وفي البيئة نفسها توقّف ROCm 10.1 و 10.2 عن الاستجابة أثناء نقل البيانات إلى GPU.

تغيير أحد الإعدادات يعيد بناء المحرك لـ GPU، وقد يستغرق ذلك بضع ثوانٍ.

### الاستخدام من متصفح على جهاز آخر

اضبط وضع بطاقة «الإدخال / الإخراج» على «الشبكة» ليجري التحويل بميكروفون وسماعات المتصفح
الذي يعرض الشاشة. لفتحه من جهاز آخر، شغّل الخادم كما يلي وافتح
`https://<عنوان IP لهذا الحاسوب>:18888/`.

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

يحتاج المتصفح إلى HTTPS لاستخدام الميكروفون. الشهادة موقَّعة ذاتيًا، لذا يعرض المتصفح تحذيرًا.
على شبكة لا تثق بها، أضف عبارة مرور باستخدام `--token`.

## مكان تخزين البيانات

| نظام التشغيل | الموقع |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

يحتوي على النماذج والإعدادات والنماذج المشتركة وذاكرة GPU المؤقتة والسجلات. استخدم `--data-dir` لتغيير الموقع.
«خيارات أخرى» ← «إدارة البيانات» تعرض حجم الاستخدام وتتيح إعادة تعيين البيانات.

## API

كل ما تفعله الشاشة متاح عبر REST API، ويمكن إرسال الصوت واستقباله عبر WebSocket.

- مرجع REST / WebSocket: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- C API لمحرك التحويل (core API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- خيارات الخادم: `vcclient-server --help`، [apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## البنية

| المجلد | المحتويات |
|---|---|
| `src/engines/rvc` | محرك الاستدلال (C++): CPU (AVX2 / NEON)، DirectML، TensorRT، ROCm، Metal |
| `src/crates/rvcn` | مغلِّف Rust للمحرك |
| `src/apps/server-core` | مخزن النماذج، الإعدادات، توجيه الصوت، خيط التحويل |
| `src/apps/vcclient-server` | خادم REST + WebSocket |
| `src/apps/gui` | الشاشة (TypeScript + React) والنافذة (Tauri) |

تعليمات البناء موجودة في ملف README لكل مجلد.

## البناء

تُبنى الحزم بالسكربتات الموجودة في `tools/package/`. يوضع الناتج في `dist-package/`.

| نظام التشغيل | السكربت | مكان البناء |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (بناء متقاطع باستخدام llvm-mingw) |
| macOS (Apple silicon) | `tools/package/package_macos.sh` | Mac |

الأدوات التي يحتاج إليها كل سكربت مذكورة في أوله.

يبني GitHub Actions (`.github/workflows/build.yml`) الحزم الثلاث بالسكربتات نفسها. عند دفع (push) وسم يبدأ بـ `v` تُبنى
الحزم وتُرفق بإصدار مسودة. يمكن أيضًا تشغيل سير العمل يدويًا؛ وعندها يكتفي بالبناء، ولا تُرفق الحزم بإصدار مسودة إلا إذا
أدخلت وسم إصدار.

### إضافة TensorRT لنظام Linux

لاستخدام TensorRT على Linux، يجب أن تكون الإضافة `librvcn_trt.so` في المجلد نفسه الذي فيه `vcclient-server`. يحتاج
بناؤها إلى SDK من NVIDIA، ولذلك لا يبنيها GitHub Actions. ابنِها كما يلي.

1. جهّز ما يلي.
   - clang++ 18
   - SDK الخاص بـ TensorRT for RTX 1.7.1 (لـ CUDA 12.9). احصل عليه من موقع NVIDIA للمطوّرين بعد الموافقة على الترخيص.
   - أرشيف مكتبات تشغيل CUDA 12.9 (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`)، وهو أحد الأرشيفات القابلة لإعادة
     التوزيع التي تنشرها NVIDIA.
2. نفّذ البناء.

   ```sh
   TENSORRT_RTX_ROOT=<مكان استخراج TensorRT-RTX-1.7.1.116> \
   CUDA_PATH=<مكان استخراج أرشيف cuda_cudart> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<مجلد الناتج> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. ضع `<مجلد الناتج>/librvcn_trt.so` في المجلد الذي استخرجت فيه الحزمة (بجوار `vcclient-server`).

تشغيل `tools/package/package_linux.sh` مع القيمتين نفسيهما لـ `TENSORRT_RTX_ROOT` و `CUDA_PATH` ينتج حزمة تتضمن الإضافة
(ومع `VCCLIENT_SKIP_TRT=1` تُستبعد الإضافة).

بعد وضع الإضافة في مكانها، نزّل مكتبات NVIDIA اللازمة وقت التشغيل من الشاشة، كما هو موضَّح في [استخدام GPU](#استخدام-gpu).

## الترخيص

هذا البرنامج منشور بموجب ترخيص MIT ([LICENSE](LICENSE)). تراخيص البرمجيات المضمّنة
معروضة في «خيارات أخرى» ← «معلومات التراخيص» على الشاشة وفي الملف `THIRD-PARTY-LICENSES.txt` ضمن الحزمة.

لكل نموذج صوت شروط استخدام يحددها مؤلفه. التزم بها عند استخدام النموذج وعند نشر
صوت محوَّل. لا تستخدم صوت شخص آخر دون موافقته لانتحال شخصيته أو لتضليل الناس.

## الدعم

إذا رغبت في دعم التطوير: [Buy Me a Coffee](https://www.buymeacoffee.com/wokad).

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
