"""Local persistence for the most recently uploaded market-data CSV."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


_DEFAULT_DIR = Path(__file__).resolve().parents[1] / ".gridstore_data"
_DATA_FILE = "last_upload.csv"
_META_FILE = "last_upload.json"


def _paths(data_dir: Optional[Path] = None) -> tuple[Path, Path, Path]:
    folder = Path(data_dir) if data_dir is not None else _DEFAULT_DIR
    return folder, folder / _DATA_FILE, folder / _META_FILE


def save_last_upload(raw: bytes, filename: str, data_dir: Optional[Path] = None) -> None:
    """Persist a validated CSV and its original filename on this machine."""
    folder, data_path, meta_path = _paths(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    data_tmp = data_path.with_suffix(".csv.tmp")
    meta_tmp = meta_path.with_suffix(".json.tmp")
    data_tmp.write_bytes(raw)
    metadata = {
        "filename": Path(filename).name or "uploaded.csv",
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    data_tmp.replace(data_path)
    meta_tmp.replace(meta_path)


def load_last_upload(data_dir: Optional[Path] = None) -> Optional[bytes]:
    """Return the last saved CSV bytes, or None when no saved upload exists."""
    _, data_path, _ = _paths(data_dir)
    return data_path.read_bytes() if data_path.is_file() else None


def last_upload_info(data_dir: Optional[Path] = None) -> Optional[dict]:
    """Return saved-upload metadata, or None when there is no saved upload."""
    _, data_path, meta_path = _paths(data_dir)
    if not data_path.is_file():
        return None
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {"filename": data_path.name, "uploaded_at": "Unknown"}


def clear_last_upload(data_dir: Optional[Path] = None) -> None:
    """Delete the locally saved CSV and metadata."""
    _, data_path, meta_path = _paths(data_dir)
    data_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
