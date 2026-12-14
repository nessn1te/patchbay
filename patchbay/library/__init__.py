"""Bed library: every scene's original, its generated takes, the pick, and where it plays on the map.

A library is a folder with library.json plus the audio and map pictures it points at (all paths relative to
the folder). `patchbay-library` builds one from your own files; the API serves it read-only at
/v1/library, and the web UI's Takes and Map tabs read it. The one thing the UI writes is your favorite take
per scene, kept in picks.json beside library.json so rebuilding the library never loses it. Libraries hold your music, so they live outside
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
        self.picks_file = self.root / "picks.json"

    @property
    def exists(self) -> bool:
        return self.index.is_file()

    def picks(self) -> dict[str, str]:
        try:
            return json.loads(self.picks_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def load(self) -> dict[str, Any]:
        lib = json.loads(self.index.read_text(encoding="utf-8"))
        picks = self.picks()
        for sc in lib.get("scenes", []):
            sc["game"] = sc.get("pick")          # the take the build config says is in the game
            if picks.get(sc["id"]) in {t["id"] for t in sc.get("takes", [])}:
                sc["pick"] = picks[sc["id"]]     # your favorite, set from the Takes screen
        return lib

    def set_pick(self, scene_id: str, take_id: str) -> None:
        """Mark a take as your favorite for a scene. Raises KeyError for an unknown scene or take."""
        scenes = {sc["id"]: sc for sc in json.loads(self.index.read_text(encoding="utf-8")).get("scenes", [])}
        if scene_id not in scenes or take_id not in {t["id"] for t in scenes[scene_id].get("takes", [])}:
            raise KeyError(f"{scene_id}/{take_id}")
        picks = self.picks()
        picks[scene_id] = take_id
        tmp = self.picks_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(picks, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.picks_file)

    def file(self, rel: str) -> Path | None:
        """Resolve a library-relative path, refusing anything outside the folder."""
        p = (self.root / rel).resolve()
        if self.root not in p.parents or not p.is_file() or p.suffix.lower() not in MEDIA:
            return None
        return p
