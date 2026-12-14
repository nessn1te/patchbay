"""Bed library: every scene's original, its generated takes, the pick, and where it plays on the map.

A library is a folder with library.json plus the audio and map pictures it points at (all paths relative to
the folder). `patchbay-library` builds one from your own files; the API serves it read-only at
/v1/library, and the web UI's Takes and Map tabs read it. The one thing the UI writes is your favorite take
per scene, kept in picks.json beside library.json so rebuilding the library never loses it. Libraries hold your music, so they live outside
the repo (PATCHBAY_LIBRARY=/path/to/library).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

MEDIA = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg",
         ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".json": "application/json"}


class Library:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.index = self.root / "library.json"
        self.picks_file = self.root / "picks.json"
        self.game_log = self.root / "in_game.json"

    @property
    def exists(self) -> bool:
        return self.index.is_file()

    @staticmethod
    def _read(p: Path) -> dict:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def picks(self) -> dict[str, str]:
        return self._read(self.picks_file)

    def _write(self, p: Path, data: dict) -> None:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(p)

    def load(self) -> dict[str, Any]:
        lib = json.loads(self.index.read_text(encoding="utf-8"))
        picks, sent = self.picks(), self._read(self.game_log)
        for sc in lib.get("scenes", []):
            # The take in the game: what the build config says, unless you've sent another one since.
            sc["game"] = sent.get(sc["id"], {}).get("take") or sc.get("pick")
            sc["can_send"] = bool(sc.get("game_file"))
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
        self._write(self.picks_file, picks)

    def send_to_game(self, scene_id: str, take_id: str) -> dict:
        """Write a take over the scene's bed file in the game (Ogg Vorbis, same name, so every Audio Zones map that
        plays this bed picks it up). The file it replaces is copied to the backups folder first. Nothing is deleted."""
        lib = json.loads(self.index.read_text(encoding="utf-8"))
        sc = next((x for x in lib.get("scenes", []) if x["id"] == scene_id), None)
        take = next((t for t in (sc or {}).get("takes", []) if t["id"] == take_id), None)
        if not sc or not take:
            raise KeyError(f"{scene_id}/{take_id}")
        if not sc.get("game_file") or not take.get("source"):
            raise ValueError("This library doesn't know where the game's bed file or this take's full-quality file is")
        src, dst = Path(take["source"]).expanduser(), Path(sc["game_file"]).expanduser()
        if not src.is_file():
            raise ValueError(f"Can't find the take's file: {src}")
        if not dst.parent.is_dir():
            raise ValueError(f"Can't find the game's beds folder: {dst.parent}")
        backup = None
        if dst.exists():
            bdir = Path(lib.get("game_backups") or self.root / "game-backups").expanduser() / time.strftime("patchbay-%Y%m%d-%H%M%S")
            bdir.mkdir(parents=True, exist_ok=True)
            backup = bdir / dst.name
            shutil.copy2(dst, backup)
        import soundfile as sf  # bundles libsndfile with Vorbis; reads wav/flac/mp3
        data, rate = sf.read(str(src), always_2d=True)
        tmp = dst.with_name(dst.stem + ".patchbay-tmp.ogg")
        sf.write(str(tmp), data, rate, format="OGG", subtype="VORBIS")
        tmp.replace(dst)
        log = self._read(self.game_log)
        log[scene_id] = {"take": take_id, "file": str(dst), "backup": str(backup) if backup else None,
                         "at": time.strftime("%Y-%m-%d %H:%M")}
        self._write(self.game_log, log)
        return {"scene": scene_id, "take": take_id, "file": str(dst), "backup": str(backup) if backup else None,
                "seconds": round(len(data) / rate, 2)}

    def file(self, rel: str) -> Path | None:
        """Resolve a library-relative path, refusing anything outside the folder."""
        p = (self.root / rel).resolve()
        if self.root not in p.parents or not p.is_file() or p.suffix.lower() not in MEDIA:
            return None
        return p
