"""Cut album pieces for beds that should sound like the album (cover mode).

A LoRA learns the album's sound (tone, space, mix). It never learns the songs themselves, so words-only beds
come out "in the style of" the album without its chords or tunes. Building a bed from a piece of the song
fixes that: ACE-Step keeps the piece's chords and melody and re-plays them through the patch.

This script makes those pieces. For each song it:
  1. splits the song into stems with Demucs (or uses your own stems with --stems),
  2. drops the drums (beds have none), and keeps the vocals only in a second "+vox" version,
  3. finds the busiest stretch of music (usually the chorus, where the motif lives), or starts at --start,
  4. cuts it to --seconds with short fades, and saves WAVs into the source folder patchbay reads.

Run with any Python that has torch (on Colab: the system Python, after `pip install demucs soundfile`):

    python prep_sources.py SONG.wav --name serial --seconds 40 --out /content/sources
    python prep_sources.py SONG.wav --name serial --seconds 123 --start 61.5 --out /content/sources
    python prep_sources.py --stems MY_STEMS_DIR --name serial ...   # bass.wav, other.wav, vocals.wav (any you have)

Output: <name>_music_<N>s.wav (no drums, no vocals), <name>_musicvox_<N>s.wav (no drums), and
<name>_window.json saying which seconds of the song were used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000  # ACE-Step's own rate
STEMS = ("drums", "bass", "other", "vocals")


def separate(song: Path) -> tuple[dict[str, np.ndarray], int]:
    """Demucs htdemucs split. Audio goes in and out through soundfile, so torchaudio's file I/O isn't needed."""
    import torch
    from demucs.apply import apply_model
    from demucs.audio import convert_audio
    from demucs.pretrained import get_model

    audio, sr = sf.read(song, dtype="float32", always_2d=True)
    model = get_model("htdemucs")
    model.eval()
    wav = convert_audio(torch.from_numpy(audio.T.copy()), sr, model.samplerate, model.audio_channels)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, split=True, overlap=0.25, progress=True)[0]
    out = out * (ref.std() + 1e-8) + ref.mean()
    if device == "cuda":
        torch.cuda.empty_cache()  # leave the GPU free for ACE-Step
    return {name: out[i].cpu().numpy().T for i, name in enumerate(model.sources)}, model.samplerate


def load_stems(folder: Path) -> tuple[dict[str, np.ndarray], int]:
    stems, rate = {}, None
    for name in STEMS:
        hits = sorted(folder.glob(f"{name}.*")) + sorted(folder.glob(f"*{name}*.wav"))
        if hits:
            a, r = sf.read(hits[0], dtype="float32", always_2d=True)
            if rate and r != rate:
                raise SystemExit(f"{hits[0].name} is {r} Hz, the other stems are {rate} Hz")
            stems[name], rate = a, r
    if not stems:
        raise SystemExit(f"No stems in {folder} (want files named like bass.wav, other.wav, vocals.wav)")
    n = max(len(a) for a in stems.values())
    return {k: np.pad(a, ((0, n - len(a)), (0, 0))) for k, a in stems.items()}, rate


def resample(a: np.ndarray, rate: int) -> np.ndarray:
    if rate == SR:
        return a
    n = int(round(len(a) * SR / rate))
    x = np.linspace(0, len(a) - 1, n)
    return np.stack([np.interp(x, np.arange(len(a)), a[:, c]) for c in range(a.shape[1])], 1).astype(np.float32)


def busiest_start(music: np.ndarray, seconds: float) -> float:
    """Start of the loudest stretch of the drumless music (a 1-second RMS envelope, best window average)."""
    mono = music.mean(1)
    per = np.sqrt(np.add.reduceat(mono**2, np.arange(0, len(mono), SR)) / SR)
    win = int(seconds)
    if len(per) <= win:
        return 0.0
    sums = np.convolve(per, np.ones(win), "valid")
    return float(np.argmax(sums))


def cut(a: np.ndarray, start: float, seconds: float, fade: float = 0.5) -> np.ndarray:
    s = int(start * SR)
    piece = a[s:s + int(seconds * SR)].copy()
    if len(piece) < int(seconds * SR):  # song shorter than the bed: loop it rather than leave silence
        reps = int(np.ceil(seconds * SR / max(len(piece), 1)))
        piece = np.tile(piece, (reps, 1))[: int(seconds * SR)]
    f = int(fade * SR)
    ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
    piece[:f] *= ramp
    piece[-f:] *= ramp[::-1]
    peak = np.abs(piece).max()
    return piece / peak * 0.89 if peak > 0 else piece  # about -1 dBFS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("song", nargs="?", type=Path, help="the full song (WAV/FLAC/MP3)")
    ap.add_argument("--stems", type=Path, help="use your own stems folder instead of splitting the song")
    ap.add_argument("--name", required=True, help="short name, e.g. serial")
    ap.add_argument("--seconds", type=float, default=40.0, help="piece length = bed length (ACE-Step locks it)")
    ap.add_argument("--start", type=float, help="start second; default = busiest stretch of music")
    ap.add_argument("--out", type=Path, default=Path("sources"))
    a = ap.parse_args()
    if not a.song and not a.stems:
        ap.error("give a song file or --stems")

    stems, rate = load_stems(a.stems) if a.stems else separate(a.song)
    stems = {k: resample(v, rate) for k, v in stems.items()}
    zero = np.zeros_like(next(iter(stems.values())))
    music = stems.get("bass", zero) + stems.get("other", zero)
    vox = music + stems.get("vocals", zero)
    start = a.start if a.start is not None else busiest_start(music, a.seconds)

    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"{int(round(a.seconds))}s"
    files = {}
    for kind, mix in (("music", music), ("musicvox", vox)):
        if kind == "musicvox" and "vocals" not in stems:
            continue
        path = a.out / f"{a.name}_{kind}_{tag}.wav"
        sf.write(path, cut(mix, start, a.seconds), SR, subtype="PCM_24")
        files[kind] = path.name
        print("wrote", path, flush=True)
    window = {"song": str(a.song or a.stems), "start": round(start, 2), "seconds": a.seconds, "files": files}
    (a.out / f"{a.name}_window.json").write_text(json.dumps(window, indent=2) + "\n")
    print(f"used {start:.1f}s to {start + a.seconds:.1f}s of the song", flush=True)


if __name__ == "__main__":
    main()
