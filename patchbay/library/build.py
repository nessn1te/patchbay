"""patchbay-library: build the bed library the Takes and Map tabs read.

    patchbay-library build CONFIG OUT     transcode, measure and index your beds (config: see below)
    patchbay-library demo OUT             a small demo library made with the mock synth (no files needed)

CONFIG (JSON):
{
  "title": "Killing Chiron",
  "scenes": [
    {"level": 6, "song": "Serial", "scene": "snow",
     "original": "/path/to/hand-scored.ogg",            # optional
     "human": "/path/to/painted-over.wav",              # optional
     "takes": [{"file": "/path/L6-serial-snow-s777.mp3", "seed": 777, "strength": 1.0,
                "caption": "...", "batch": "run2-beds"}],
     "pick": "s777",                                     # id of the take that is in the game
     "stream": "beds/snow_scene_bed.ogg"},              # how zone maps refer to this scene's bed
  ],
  "maps": [{"tscn": "/path/l6_audio.tscn", "level": 6, "title": "L6 Serial",
            "backdrop": {"png": "/path/l6.png", "x_min": -50, "x_max": 50, "z_min": -50, "z_max": 50}}]
}
Audio becomes MP3 (FFmpeg) so every browser plays it; each file also gets waveform peaks in library.json.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from .godot import read_map

PEAKS = 240


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def decode(path: Path) -> np.ndarray:
    """Mono float samples at 8 kHz (plenty for a waveform)."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path)) as w:
                if w.getsampwidth() == 2:
                    raw = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
                    return raw.reshape(-1, w.getnchannels()).mean(axis=1)[:: max(1, w.getframerate() // 8000)]
        except wave.Error:
            pass
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(out, "<f4")


def measure(path: Path) -> dict:
    cache = path.with_name(path.name + ".peaks.json")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return json.loads(cache.read_text())
    m = _measure(path)
    cache.write_text(json.dumps(m))
    return m


def _measure(path: Path) -> dict:
    x = decode(path)
    if not len(x):
        return {"seconds": 0, "peaks": []}
    chunks = np.array_split(np.abs(x), PEAKS)
    peaks = np.array([c.max() if len(c) else 0 for c in chunks])
    top = peaks.max() or 1.0
    return {"seconds": round(len(x) / 8000, 2), "peaks": [round(float(p / top), 3) for p in peaks]}


def to_mp3(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return  # already built: rebuilding a library only redoes what changed
    if shutil.which("ffmpeg") is None:
        if src.suffix.lower() in (".mp3", ".wav"):
            shutil.copyfile(src, dst.with_suffix(src.suffix))
            return
        sys.exit("ffmpeg is needed to convert " + src.name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "2", "-b:a", "160k", str(dst)], check=True)


def add_audio(src: str | Path, out: Path, rel: str, label: str, extra: dict | None = None) -> dict:
    src = Path(src).expanduser()
    if not src.is_file():
        print(f"  missing: {src}", file=sys.stderr)
        return {}
    dst = out / rel
    to_mp3(src, dst)
    if not dst.exists():
        dst = dst.with_suffix(src.suffix)
        rel = str(Path(rel).with_suffix(src.suffix))
    return {"label": label, "file": rel, **measure(dst), **(extra or {})}


def bed_key(stream: str) -> str:
    """'res://.../beds/alt/x.ogg', 'beds/alt/x.ogg' and 'alt/x.ogg' all give 'alt/x.ogg'."""
    return stream.split("/beds/")[-1].removeprefix("beds/")


def build(cfg: dict, out: Path, cfg_dir: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    # Paths as the machine that serves the library sees them (the build may run elsewhere, e.g. a VM).
    frm, to = (cfg.get("path_map") or ["", ""])
    local = lambda p: (to + str(p)[len(frm):]) if p and frm and str(p).startswith(frm) else (str(p) if p else None)
    lib = {"title": cfg.get("title", "Library"), "scenes": [], "maps": [],
           "game_backups": local(cfg.get("game_backups"))}
    stream_to_scene = {}
    for sc in cfg["scenes"]:
        sid = f"l{sc['level']}-{slug(sc['scene'])}"
        print(f"{sid}", flush=True)
        base = f"audio/{sid}"
        entry = {"id": sid, "level": sc["level"], "song": sc.get("song", ""), "scene": sc["scene"],
                 "bpm": sc.get("bpm"), "key": sc.get("key"), "pick": sc.get("pick"), "notes": sc.get("notes", ""),
                 "original": None, "human": None, "takes": [],
                 "game_file": local(sc.get("game_file"))}
        if sc.get("original"):
            entry["original"] = add_audio(sc["original"], out, f"{base}/original.mp3", "Hand-scored") or None
        if sc.get("human"):
            entry["human"] = add_audio(sc["human"], out, f"{base}/human.mp3", "Your paint-over") or None
        for t in sc.get("takes", []):
            tid = t.get("id") or f"s{t['seed']}" + (f"-str{round(t['strength'] * 100)}" if t.get("strength") not in (None, 1.0, 0.8) else "")
            meta = {k: t.get(k) for k in ("seed", "strength", "caption", "batch", "steps") if t.get(k) is not None}
            a = add_audio(t["file"], out, f"{base}/{tid}.mp3", f"Seed {t['seed']}", {"id": tid, "patch": t.get("patch", "chiron"), "source": local(t["file"]), **meta})
            if a:
                entry["takes"].append(a)
        for s in [sc.get("stream")] + sc.get("alt_streams", []):
            if s:
                stream_to_scene[bed_key(s)] = sid
        lib["scenes"].append(entry)

    for m in cfg.get("maps", []):
        mp = read_map(Path(m["tscn"]).expanduser())
        mp.update({"level": m.get("level"), "title": m.get("title", mp["id"]), "backdrop": None})
        for z in mp["zones"]:
            for b in z["beds"]:
                tail = bed_key(b["stream"])
                b["scene"] = stream_to_scene.get(tail)
                b["alt"] = tail.startswith("alt/")
        # One top-down picture per place (a map can cover several linked scenes, e.g. lake + raft).
        mp["backdrops"] = []
        for bd in m.get("backdrops") or ([m["backdrop"]] if m.get("backdrop") else []):
            png = Path(bd["png"]).expanduser()
            if not png.is_file():
                continue
            place = bd.get("place", "")
            rel = f"maps/{mp['id']}{'__' + slug(place) if place else ''}{png.suffix}"
            (out / "maps").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(png, out / rel)
            mp["backdrops"].append({"place": place, "file": rel, "dim": bd.get("display_dim", 0.15),
                                    **{k: bd[k] for k in ("x_min", "x_max", "z_min", "z_max")}})
        mp["backdrop"] = mp["backdrops"][0] if mp["backdrops"] else None
        lib["maps"].append(mp)
    (out / "library.json").write_text(json.dumps(lib, indent=1))
    return lib


def demo(out: Path) -> dict:
    """Two levels of stand-in beds from the mock synth, with zone maps, so the tabs work without your files."""
    from ..backends.mock import render_bed, write_wav
    from ..presets import LEVELS

    tmp = out / "_src"
    tmp.mkdir(parents=True, exist_ok=True)
    scenes, maps = [], []
    for lvl in (3, 6):
        L = LEVELS[lvl]
        for i, sc in enumerate(L.scenes[:3]):
            def make(name, seed, strength):
                p = tmp / f"{lvl}-{slug(sc)}-{name}.wav"
                write_wav(p, render_bed(20, L.bpm, L.key, seed, strength))
                return str(p)
            takes = [{"file": make(f"s{s}", s, st), "seed": s, "strength": st, "caption": L.caption(sc)}
                     for s, st in ((777, 1.0), (222, 0.8))]
            scenes.append({"level": lvl, "song": L.song, "scene": sc, "bpm": L.bpm, "key": L.key,
                           "original": make("orig", 5 + i, 0.0), "takes": takes, "pick": "s222" if i % 2 else "s777",
                           "stream": f"beds/{slug(sc)}_scene_bed.ogg", "notes": "Demo bed from the mock synth."})
    cfg = {"title": "Demo library (mock synth)", "scenes": scenes, "maps": maps}
    lib = build(cfg, out, out)
    # Hand-made demo zone maps (what read_map returns for a real Audio Zones scene).
    for lvl, places in ((3, ["basement", "rooftop", "subway"]), (6, ["loop", "snow"])):
        zones = [{"name": "Whole level", "shape": "box", "x": 0, "z": 0, "yaw_deg": 0, "m": [1, 0, 0, 1], "w": 60, "d": 44, "r": 5,
                  "fade": 0, "priority": 0, "places": [], "beds": [{"layer": "bed", "stream": "", "scene": f"l{lvl}-{slug(places[0])}", "alt": False}]}]
        for i, pl in enumerate(places[1:]):
            zones.append({"name": pl.title(), "shape": "sphere", "x": -14 + 26 * i, "z": -6 + 12 * i, "yaw_deg": 0, "m": [1, 0, 0, 1],
                          "w": 10, "d": 10, "r": 9, "fade": 3, "priority": 1, "places": [],
                          "beds": [{"layer": pl, "stream": "", "scene": f"l{lvl}-{slug(pl)}", "alt": False}]})
        lib["maps"].append({"id": f"l{lvl}_demo", "root": "", "level": lvl, "title": f"L{lvl} {LEVELS[lvl].song}",
                            "backdrop": None, "zones": zones})
    (out / "library.json").write_text(json.dumps(lib, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    return lib


def main() -> None:
    ap = argparse.ArgumentParser(prog="patchbay-library", description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("config", type=Path)
    b.add_argument("out", type=Path)
    d = sp.add_parser("demo")
    d.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.cmd == "build":
        lib = build(json.loads(a.config.read_text()), a.out, a.config.parent)
    else:
        lib = demo(a.out)
    takes = sum(len(s["takes"]) for s in lib["scenes"])
    print(f"{a.out}/library.json: {len(lib['scenes'])} scenes, {takes} takes, {len(lib['maps'])} maps")


if __name__ == "__main__":
    main()
