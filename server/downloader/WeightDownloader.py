import os
from concurrent.futures import ThreadPoolExecutor

from downloader.Downloader import download, sha256_file
from mods.log_control import VoiceChangaerLogger
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams
from Exceptions import WeightDownladException

logger = VoiceChangaerLogger.get_instance().getLogger()


def downloadWeight(voiceChangerParams: VoiceChangerParams):
    content_vec_500_onnx = voiceChangerParams.content_vec_500_onnx
    hubert_base = voiceChangerParams.hubert_base
    hubert_base_jp = voiceChangerParams.hubert_base_jp
    hubert_soft = voiceChangerParams.hubert_soft
    nsf_hifigan = voiceChangerParams.nsf_hifigan
    crepe_onnx_full = voiceChangerParams.crepe_onnx_full
    crepe_onnx_tiny = voiceChangerParams.crepe_onnx_tiny
    rmvpe = voiceChangerParams.rmvpe
    rmvpe_onnx = voiceChangerParams.rmvpe_onnx
    whisper_tiny = voiceChangerParams.whisper_tiny

    weight_files = [
        content_vec_500_onnx,
        hubert_base,
        hubert_base_jp,
        hubert_soft,
        nsf_hifigan,
        crepe_onnx_full,
        crepe_onnx_tiny,
        rmvpe,
        rmvpe_onnx,
        whisper_tiny,
    ]

    # file exists check (currently only for rvc)
    downloadParams = []
    if os.path.exists(hubert_base) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/ddPn08/rvc-webui-models/resolve/main/embeddings/hubert_base.pt",
                "saveTo": hubert_base,
                "position": 0,
            }
        )
    if os.path.exists(hubert_base_jp) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/rinna/japanese-hubert-base/resolve/main/fairseq/model.pt",
                "saveTo": hubert_base_jp,
                "position": 1,
            }
        )
    if os.path.exists(hubert_soft) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/resolve/main/ddsp-svc30/embedder/hubert-soft-0d54a1f4.pt",
                "saveTo": hubert_soft,
                "position": 2,
            }
        )
    if os.path.exists(nsf_hifigan) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/resolve/main/ddsp-svc30/nsf_hifigan_20221211/model.bin",
                "saveTo": nsf_hifigan,
                "position": 3,
            }
        )
    nsf_hifigan_config = os.path.join(os.path.dirname(nsf_hifigan), "config.json")

    if os.path.exists(nsf_hifigan_config) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/raw/main/ddsp-svc30/nsf_hifigan_20221211/config.json",
                "saveTo": nsf_hifigan_config,
                "position": 4,
            }
        )
    nsf_hifigan_onnx = os.path.join(os.path.dirname(nsf_hifigan), "nsf_hifigan.onnx")
    if os.path.exists(nsf_hifigan_onnx) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/resolve/main/ddsp-svc30/nsf_hifigan_onnx_20221211/nsf_hifigan.onnx",
                "saveTo": nsf_hifigan_onnx,
                "position": 4,
            }
        )

    if os.path.exists(crepe_onnx_full) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/resolve/main/crepe/onnx/full.onnx",
                "saveTo": crepe_onnx_full,
                "position": 5,
            }
        )
    if os.path.exists(crepe_onnx_tiny) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/resolve/main/crepe/onnx/tiny.onnx",
                "saveTo": crepe_onnx_tiny,
                "position": 6,
            }
        )

    if os.path.exists(content_vec_500_onnx) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights_gpl/resolve/main/content-vec/contentvec-f.onnx",
                "saveTo": content_vec_500_onnx,
                "position": 7,
            }
        )
    if os.path.exists(rmvpe) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights/resolve/main/rmvpe/rmvpe_20231006.pt",
                "saveTo": rmvpe,
                "position": 8,
            }
        )
    if os.path.exists(rmvpe_onnx) is False:
        downloadParams.append(
            {
                "url": "https://huggingface.co/wok000/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx",
                "saveTo": rmvpe_onnx,
                "position": 9,
            }
        )

    if os.path.exists(whisper_tiny) is False:
        downloadParams.append(
            {
                "url": "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt",
                "saveTo": whisper_tiny,
                "position": 10,
            }
        )

    # Operators can supply a local mirror without editing source. Example:
    # VCCLIENT_WEIGHT_URL_WHISPER_TINY=https://mirror.example/tiny.pt
    for item in downloadParams:
        key = next((name for name, path in vars(voiceChangerParams).items() if path == item["saveTo"]), None)
        if key:
            item["url"] = os.getenv(f"VCCLIENT_WEIGHT_URL_{key.upper()}", item["url"])
            item["sha256"] = os.getenv(f"VCCLIENT_WEIGHT_SHA256_{key.upper()}")
        # OpenAI publishes the SHA-256 as the penultimate URL path component.
        if item["saveTo"] == whisper_tiny and not item.get("sha256"):
            candidate = item["url"].rstrip("/").split("/")[-2]
            if len(candidate) == 64:
                item["sha256"] = candidate
    optional_weights = {whisper_tiny, hubert_base_jp}
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [(item, pool.submit(download, item)) for item in downloadParams]
    for item, future in futures:
        try:
            future.result()
        except Exception as exc:
            if item["saveTo"] == whisper_tiny:
                logger.warning("Optional Whisper weight unavailable: %s. Set VCCLIENT_WEIGHT_URL_WHISPER_TINY to a mirror if needed.", exc)
            elif item["saveTo"] == hubert_base_jp:
                logger.warning(
                    "Optional Japanese HuBERT weight unavailable (%s). Standard ContentVec/HuBERT RVC models still work; "
                    "set VCCLIENT_WEIGHT_URL_HUBERT_BASE_JP if you use Japanese-HuBERT DDPN models.",
                    exc,
                )
            else:
                failures.append(str(exc))
    if failures:
        raise WeightDownladException("; ".join(failures))
    for weight in weight_files:
        if os.path.isfile(weight):
            logger.debug("weight file [%s]: %s bytes", weight, os.path.getsize(weight))
        elif weight not in optional_weights:
            raise WeightDownladException(f"required weight is missing: {weight}")
