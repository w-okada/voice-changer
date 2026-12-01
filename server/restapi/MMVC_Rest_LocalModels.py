from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response

LocalModelKind = Literal["live2d-zip", "live2d-folder", "vrm", "rar-needs-extract"]


def _candidate_model_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("KAGEVOX_MODELS_DIR", "").strip()
    if env_dir:
        for part in env_dir.split(os.pathsep):
            if part.strip():
                dirs.append(Path(part.strip()).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "Models",
        repo_root / "models",
        repo_root / "server" / "models",
        Path.home() / "Models",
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


def _model_id(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def _folder_has_live2d(folder: Path) -> bool:
    try:
        for root, _, files in os.walk(folder):
            for fname in files:
                if fname.lower().endswith(".model3.json"):
                    return True
            # Only inspect 2 levels deep for fast directory scans
            rel = Path(root).relative_to(folder)
            if len(rel.parts) >= 2:
                continue
    except OSError:
        return False
    return False


def _dir_size_bytes(folder: Path) -> int:
    total = 0
    for root, _, files in os.walk(folder):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def scan_local_models() -> tuple[list[dict], dict[str, tuple[Path, LocalModelKind]], list[str]]:
    """Scan local Models directories (Open-LLM-VTuber style) for Live2D & VRM avatars."""
    scanned_dirs = _candidate_model_dirs()
    entries: list[dict] = []
    lookup: dict[str, tuple[Path, LocalModelKind]] = {}

    for base in scanned_dirs:
        try:
            children = sorted(base.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if child.name.startswith("."):
                continue
            kind: LocalModelKind | None = None
            size_bytes = 0
            display_name = child.stem

            if child.is_file():
                low = child.name.lower()
                if low.endswith(".zip"):
                    kind = "live2d-zip"
                elif low.endswith(".vrm"):
                    kind = "vrm"
                elif low.endswith(".rar"):
                    kind = "rar-needs-extract"
                if kind is not None:
                    try:
                        size_bytes = child.stat().st_size
                    except OSError:
                        continue
                    if size_bytes == 0:
                        continue
            elif child.is_dir() and _folder_has_live2d(child):
                kind = "live2d-folder"
                display_name = child.name
                size_bytes = _dir_size_bytes(child)

            if kind is None:
                continue

            mid = _model_id(child)
            if mid in lookup:
                continue
            lookup[mid] = (child, kind)
            entries.append(
                {
                    "id": mid,
                    "name": display_name,
                    "filename": child.name,
                    "kind": kind,
                    "sizeBytes": size_bytes,
                    "sourceDir": base.name,
                }
            )

    return entries, lookup, [str(d) for d in scanned_dirs]


def _pack_folder_to_zip_bytes(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for root, _, files in os.walk(folder):
            for fname in files:
                full = Path(root) / fname
                rel = full.relative_to(folder.parent).as_posix()
                zf.write(full, arcname=rel)
    return buf.getvalue()


class MMVC_Rest_LocalModels:
    def __init__(self) -> None:
        self.router = APIRouter()
        self.router.add_api_route("/api/local-models", self.list_models, methods=["GET"])
        self.router.add_api_route("/api/local-models/{model_id}/download", self.download_model, methods=["GET"])

    def list_models(self):
        entries, _, scanned = scan_local_models()
        return {"status": "OK", "models": entries, "scannedDirs": scanned}

    def download_model(self, model_id: str):
        _, lookup, _ = scan_local_models()
        found = lookup.get(model_id)
        if not found:
            raise HTTPException(status_code=404, detail="Local model not found.")
        path, kind = found
        if kind == "rar-needs-extract":
            raise HTTPException(
                status_code=415,
                detail="RAR archives must be extracted to a folder (or repacked as .zip) before browser loading.",
            )
        if kind == "live2d-folder":
            payload = _pack_folder_to_zip_bytes(path)
            return Response(
                content=payload,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{path.name}.zip"'},
            )
        media = "application/zip" if kind == "live2d-zip" else "model/gltf-binary"
        return FileResponse(path=str(path), media_type=media, filename=path.name)
