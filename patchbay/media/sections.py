"""sections.json: the editable plan for one song (which parts to keep), plus lyric helpers."""
from __future__ import annotations

import json
import re
import string
from pathlib import Path

from .analyze import Analysis, analyze

SECTIONS = "sections.json"


def lyric_sections(lyrics: str) -> list[str]:
    """'[Chorus]\\n...\\n[Verse]' -> ['Chorus', 'Verse']; tags like '[Outro - guitar]' -> 'Outro - guitar'."""
    return [m.strip() for m in re.findall(r"^\s*\[([^\]]+)\]", lyrics, re.M)]


def unique_lyric_blocks(lyrics: str) -> int:
    """How many distinct sung sections there are (a repeated chorus with the same words counts once)."""
    blocks = re.split(r"^\s*\[[^\]]+\]\s*$", lyrics, flags=re.M)
    texts = {re.sub(r"\W+", " ", b).strip().lower() for b in blocks}
    return len({t for t in texts if t})


def form_string(groups: list[int]) -> str:
    """Group ids -> song form in letters, like 'A B C B D B'."""
    letters = string.ascii_uppercase
    return " ".join(letters[g % 26] for g in groups)


def plan_for_song(song_dir: Path, bpm: float | None = None) -> dict:
    meta_path = song_dir / "song.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    bpm = bpm or meta.get("bpm")
    if not bpm:
        raise ValueError(f"{song_dir.name}: needs a bpm in song.json (the analysis cuts on bar lines)")
    audio = next((song_dir / n for n in ("mix.wav", "mix.flac", "mix.mp3") if (song_dir / n).exists()), None)
    if audio is None:
        raise FileNotFoundError(f"{song_dir}: no mix.wav")
    a: Analysis = analyze(audio, float(bpm))
    lyrics = (song_dir / "lyrics.txt").read_text() if (song_dir / "lyrics.txt").exists() else ""
    groups = [s.group for s in a.segments]
    for s in a.segments:
        s.label = form_string([s.group])
    d = a.to_dict()
    kept = [s for s in a.segments if s.keep]
    d.update({
        "song": song_dir.name,
        "source": "auto",  # change to "manual" after you fix it by ear; auto runs won't overwrite it
        "audio": audio.name,
        "form": form_string(groups),
        "lyric_tags": lyric_sections(lyrics),
        "kept_seconds": round(sum(s.length for s in kept), 2),
        "note": "Draft from audio analysis. Listen, then edit start/end/keep and set source to manual.",
    })
    return d


def write_plan(song_dir: Path, force: bool = False) -> tuple[dict, bool]:
    """Write sections.json unless a hand-edited one is already there. Returns (plan, written)."""
    path = song_dir / SECTIONS
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("source") == "manual" and not force:
            return existing, False
    plan = plan_for_song(song_dir)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    return plan, True


def kept_regions(plan: dict, max_seconds: float | None = None, join_gap: float = 0.05) -> list[tuple[float, float]]:
    """Kept segments, merged where they touch, cut off at max_seconds."""
    regions: list[list[float]] = []
    for s in plan["segments"]:
        if not s.get("keep"):
            continue
        if regions and abs(s["start"] - regions[-1][1]) <= join_gap:
            regions[-1][1] = s["end"]
        else:
            regions.append([s["start"], s["end"]])
    if max_seconds:
        out, total = [], 0.0
        for s, e in regions:
            if total >= max_seconds:
                break
            e = min(e, s + max_seconds - total)
            out.append([s, e])
            total += e - s
        regions = out
    return [(round(s, 3), round(e, 3)) for s, e in regions]


def hook_start(plan: dict) -> float:
    """Where the preview starts: the first time the most-repeated section plays (usually the hook)."""
    segs = plan["segments"]
    counts: dict[int, int] = {}
    for s in segs:
        counts[s["group"]] = counts.get(s["group"], 0) + 1
    top = max(counts, key=lambda g: (counts[g], -min(s["start"] for s in segs if s["group"] == g)))
    return next(s["start"] for s in segs if s["group"] == top)
