"""Bed library: every scene's original, its generated takes, the pick, and where it plays on the map.

A library is a folder with library.json plus the audio and map pictures it points at (all paths relative to
the folder). `patchbay-library` builds one from your own files; the API serves it read-only at
/v1/library, and the web UI's Takes and Map tabs read it. Libraries hold your music, so they live outside
the repo (PATCHBAY_LIBRARY=/path/to/library).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MEDIA = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg",
         ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".json": "application/json"}


class Library:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.index = self.root / "library.json"

    @property
    def exists(self) -> bool:
        return self.index.is_file()

    def load(self) -> dict[str, Any]:
        return json.loads(self.index.read_text(encoding="utf-8"))

    def file(self, rel: str) -> Path | None:
        """Resolve a library-relative path, refusing anything outside the folder."""
        p = (self.root / rel).resolve()
        if self.root not in p.parents or not p.is_file() or p.suffix.lower() not in MEDIA:
            return None
        return p
