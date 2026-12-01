from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}
DEFAULT_FISH_SPEECH_URL = os.environ.get("KAGEVOX_FISH_SPEECH_URL", "http://127.0.0.1:8080").rstrip("/")


def _candidate_reference_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("KAGEVOX_VOICE_REFS_DIR", "").strip()
    if env_dir:
        for part in env_dir.split(os.pathsep):
            if part.strip():
                dirs.append(Path(part.strip()).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "server" / "voice_references",
        repo_root / "Music",
        Path.home() / "Music",
    ):
        dirs.append(cand)

    unique: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        try:
            resolved = d.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen or not resolved.is_dir():
            continue
        seen.add(key)
        unique.append(resolved)
    return unique


def _ref_id(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def _infer_name_and_transcript(path: Path) -> tuple[str, str]:
    """Infer clean character name and transcript from a sidecar .txt or Fish Audio filename."""
    sidecar = path.with_suffix(".txt")
    if sidecar.is_file():
        try:
            txt = sidecar.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return path.stem.split("-", 1)[0].strip() or path.stem, txt
        except OSError:
            pass

    stem = path.stem
    # Fish Audio exported clips often look like:
    # "Hinata-2026-12-01-18-24-Hi-Neo-Red-,-I-am-Hinata-Hyuga.-I-though-you-loo"
    m = re.match(r"^([^-_]+)[-_]\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-(.+)$", stem)
    if m:
        char_name = m.group(1).strip()
        raw_text = m.group(2).replace("-", " ")
        raw_text = re.sub(r"\s+([,.!?])", r"\1", raw_text).strip()
        return char_name, raw_text
    return stem, ""


def scan_voice_references() -> tuple[list[dict], dict[str, Path], list[str]]:
    scanned_dirs = _candidate_reference_dirs()
    entries: list[dict] = []
    lookup: dict[str, Path] = {}

    for base in scanned_dirs:
        try:
            children = sorted(base.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if not child.is_file() or child.name.startswith("."):
                continue
            if child.suffix.lower() not in AUDIO_EXTS:
                continue
            try:
                size_bytes = child.stat().st_size
            except OSError:
                continue
            if size_bytes == 0 or size_bytes > 25 * 1024 * 1024:
                continue
            rid = _ref_id(child)
            if rid in lookup:
                continue
            char_name, suggested_text = _infer_name_and_transcript(child)
            lookup[rid] = child
            entries.append(
                {
                    "id": rid,
                    "name": char_name,
                    "filename": child.name,
                    "suggestedText": suggested_text,
                    "sizeBytes": size_bytes,
                    "sourceDir": base.name,
                }
            )
    return entries, lookup, [str(d) for d in scanned_dirs]


def _normalize_local_fish_url(raw_url: Optional[str]) -> str:
    url = (raw_url or DEFAULT_FISH_SPEECH_URL).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Fish Speech server URL must start with http:// or https://")
    return url


def _check_fish_health(base_url: str) -> bool:
    try:
        req = urllib.request.Request(f"{base_url}/v1/health", method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as res:
            return 200 <= res.status < 300
    except Exception:
        return False


class FishSpeechTtsBody(BaseModel):
    text: str
    referenceId: Optional[str] = None
    referenceAudioBase64: Optional[str] = None
    referenceText: str = ""
    fishSpeechUrl: Optional[str] = None
    chunkLength: int = 200
    format: str = "wav"


class MMVC_Rest_FishSpeech:
    def __init__(self) -> None:
        self.router = APIRouter()
        self.router.add_api_route("/api/fish-speech/references", self.list_references, methods=["GET"])
        self.router.add_api_route("/api/fish-speech/tts", self.synthesize_tts, methods=["POST"])

    def list_references(self, fishSpeechUrl: Optional[str] = None):
        entries, _, scanned = scan_voice_references()
        target = _normalize_local_fish_url(fishSpeechUrl)
        return {
            "status": "OK",
            "fishSpeechUrl": target,
            "fishSpeechOnline": _check_fish_health(target),
            "references": entries,
            "scannedDirs": scanned,
        }

    def synthesize_tts(self, body: FishSpeechTtsBody):
        text = body.text.strip()
        if len(text) < 2:
            raise HTTPException(status_code=400, detail="Enter at least 2 characters to synthesize.")

        target = _normalize_local_fish_url(body.fishSpeechUrl)
        references: list[dict] = []

        if body.referenceId:
            entries, lookup, _ = scan_voice_references()
            ref_path = lookup.get(body.referenceId)
            if not ref_path:
                raise HTTPException(status_code=404, detail="Local voice reference clip not found.")
            raw_audio = ref_path.read_bytes()
            ref_text = body.referenceText.strip()
            if not ref_text:
                matched = next((e for e in entries if e["id"] == body.referenceId), None)
                ref_text = matched["suggestedText"] if matched else ""
            references.append(
                {
                    "audio": base64.b64encode(raw_audio).decode("ascii"),
                    "text": ref_text,
                }
            )
        elif body.referenceAudioBase64:
            references.append(
                {
                    "audio": body.referenceAudioBase64,
                    "text": body.referenceText.strip(),
                }
            )

        fmt = body.format if body.format in ("wav", "mp3", "opus", "pcm") else "wav"
        payload = json.dumps(
            {
                "text": text,
                "chunk_length": max(100, min(1000, int(body.chunkLength))),
                "format": fmt,
                "references": references,
                "normalize": True,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{target}/v1/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as res:
                audio_bytes = res.read()
                content_type = res.headers.get("Content-Type") or (
                    "audio/mpeg" if fmt == "mp3" else "audio/wav"
                )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            raise HTTPException(
                status_code=exc.code,
                detail=f"Local Fish Speech server returned HTTP {exc.code}: {err_body}",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Local Fish Speech server is unreachable at {target}. "
                    "Start it free & locally with ./start_fish_speech.sh (or start_fish_speech.bat)."
                ),
            ) from exc

        return Response(content=audio_bytes, media_type=content_type)
