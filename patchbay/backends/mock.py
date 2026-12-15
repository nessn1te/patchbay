"""A tiny CPU "synth" that stands in for the real models.

It lets anyone run the whole stack (API, queue, MCP, Docker) on a laptop with no GPU and no weights.
It reads the same inputs as the real backend (tempo, key, seed, patch) and makes a real, playable bed:
- base model only  -> plain sine pads
- with a patch     -> the "character" layer switches on (detuned saw, pulse, tape wobble, hiss)
so an A/B between base and patch is audible even in mock mode.
"""
from __future__ import annotations

import re
import struct
import wave
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .base import AudioSpec, Backend, ImageSpec, PatchNotFound

SR = 44100
NOTE = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6,
        "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}
MOCK_PATCHES = {"audio": ["chiron"], "image": ["fyre"]}


def parse_key(key: str | None) -> tuple[int, bool]:
    """'A minor' -> (MIDI root in octave 3, is_minor). Defaults to A minor."""
    m = re.match(r"\s*([A-Ga-g])([#b]?)\s*(major|minor|maj|min|m)?", key or "")
    if not m:
        return 57, True
    root = NOTE[(m.group(1) + m.group(2)).upper()]
    minor = (m.group(3) or "minor").lower() in ("minor", "min", "m")
    return 48 + root, minor


def midi_hz(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def render_bed(duration: float, bpm: int, key: str | None, seed: int, character: float) -> np.ndarray:
    """character = patch strength: 0 is the bare base sound, 1 is the full patch."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    t = np.arange(n) / SR
    root, minor = parse_key(key)
    # Chord roots in semitones from the key root, 2 bars each.
    prog = [0, 8, 3, 10] if minor else [0, 7, 9, 5]
    r = int(rng.integers(4))
    prog = prog[r:] + prog[:r]  # the seed picks where the loop starts
    third = 3 if minor else 4
    bar = 4 * 60.0 / bpm
    chord_len = 2 * bar
    out = np.zeros((n, 2))

    # Slow tape wobble only on the patched sound.
    wobble = 1 + 0.003 * character * np.sin(2 * np.pi * 0.35 * t)
    idx = (t // chord_len).astype(int)
    for c in range(int(np.ceil(duration / chord_len))):
        mask = idx == c
        if not mask.any():
            continue
        tc = t[mask] - c * chord_len
        env = np.minimum(1, tc / 1.2) * np.minimum(1, (chord_len - tc) / 0.8)  # soft attack and release
        deg = prog[c % len(prog)]
        # Chord quality follows the scale: minor key i, VI, III, VII -> m, M, M, M.
        q = third if deg == 0 else (4 if minor else (3 if deg == 9 else 4))
        for i, iv in enumerate((0, q, 7, 12 + rng.choice([0, 2, 7]))):
            f = midi_hz(root + deg + iv) * wobble[mask]
            phase = 2 * np.pi * np.cumsum(np.broadcast_to(f, tc.shape)) / SR
            tone = np.sin(phase)
            if character > 0:  # a few saw harmonics, slightly detuned per side = width
                for h in (2, 3, 4):
                    tone = tone + character * np.sin(h * phase * 1.002) / (h * 2.2)
            pan = 0.5 + 0.3 * np.sin(i * 1.7 + seed)
            out[mask, 0] += tone * env * (1 - pan)
            out[mask, 1] += tone * env * pan

    if character > 0:
        if bpm:  # soft sub pulse on each beat
            beat = 60.0 / bpm
            tb = t % beat
            kick = np.sin(2 * np.pi * (45 + 40 * np.exp(-tb * 30)) * tb) * np.exp(-tb * 9)
            out += 0.35 * character * kick[:, None]
        hiss = rng.standard_normal((n, 2))
        hiss = np.cumsum(hiss, axis=0)  # brown-ish
        hiss -= np.convolve(hiss[:, 0], np.ones(2048) / 2048, "same")[:, None]
        out += 0.04 * character * hiss / (np.abs(hiss).max() + 1e-9)
        out = _lowpass(out, cutoff_hz=1800 + 6000 * (1 - min(character, 1)))  # round off the saws

    fade = min(int(0.05 * SR), n // 4)
    if fade:
        ramp = np.linspace(0, 1, fade)[:, None]
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    peak = np.abs(out).max() or 1.0
    return (out / peak * 0.7).astype(np.float32)


def _lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Gentle 12 dB/oct low-pass done in the frequency domain (no scipy needed)."""
    spec = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1 / SR)
    spec *= (1 / (1 + (f / cutoff_hz) ** 2))[:, None]
    return np.fft.irfft(spec, n=x.shape[0], axis=0)


def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def write_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class MockBackend(Backend):
    name = "mock"
    kinds = frozenset({"audio", "image"})

    def list_patches(self, kind: str) -> list[str]:
        return sorted(set(super().list_patches(kind)) | set(MOCK_PATCHES.get(kind, [])))

    def _check(self, kind: str, patch: str | None) -> None:
        if patch and patch not in self.list_patches(kind):
            raise PatchNotFound(f"No {kind} patch {patch!r}. Available: {self.list_patches(kind)}")

    def generate_audio(self, spec: AudioSpec, out_path: Path) -> dict[str, Any]:
        self._check("audio", spec.patch)
        # A source-built take changes with the source and its knobs, like the real cover task would.
        seed = spec.seed
        if spec.source:
            seed = (seed + zlib.crc32(f"{Path(spec.source).name}|{spec.cover_strength}|{spec.melody}".encode())) % 2**31
        audio = render_bed(spec.duration, spec.bpm or 95, spec.key, seed, character=spec.strength if spec.patch else 0.0)
        write_wav(out_path, audio)
        meta = {"sample_rate": SR, "seconds": round(len(audio) / SR, 2), "mock": True}
        if spec.source:
            meta.update(source=Path(spec.source).name, cover_strength=spec.cover_strength, melody=spec.melody)
        return meta

    def generate_image(self, spec: ImageSpec, out_path: Path) -> dict[str, Any]:
        self._check("image", spec.patch)
        rng = np.random.default_rng(spec.seed)
        h, w = spec.height // 4, spec.width // 4  # small preview; the real backend renders full size
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.zeros((h, w, 3)) + np.array([245, 240, 232])  # off-white fur
        if spec.patch:  # calico patches: orange and dark purple blobs
            for color in ([231, 130, 50], [70, 40, 90]) * 3:
                cy, cx, r = rng.integers(0, h), rng.integers(0, w), rng.integers(h // 8, h // 3)
                img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = color
        else:
            img *= (0.85 + 0.15 * yy / h)[..., None]
        write_png(out_path, img)
        return {"width": w, "height": h, "mock": True}

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "gpu": False, "note": "Stand-in synth for local runs; no model weights."}
