"""Find a song's sections and which ones repeat, from the audio alone (numpy + ffmpeg, no ML).

How it hears the song:
1. Cut the song into half-bar cells using the known tempo.
2. Describe each cell by its harmony (chroma: how much of each of the 12 notes) and its tone colour
   (energy in 24 frequency bands).
3. Compare every cell with every other cell (a self-similarity matrix). A chorus that comes back shows up
   as a bright diagonal stripe: cell i sounds like cell j, i+1 like j+1, and so on.
4. Boundaries are where the song suddenly stops sounding like itself (novelty peaks).
5. A section is a repeat when it lines up along such a stripe with an earlier section.

It is a draft for a person to check by ear: it writes sections.json, which you can edit before trimming.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SR = 22050
N_FFT = 4096
HOP = 1024


@dataclass
class Segment:
    start: float
    end: float
    label: str = ""
    group: int = 0           # segments with the same group sound like the same section
    repeat_of: int | None = None  # index of the first segment in its group, if this one is a repeat
    repeat_score: float = 0.0
    keep: bool = True
    loudness_db: float = 0.0

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class Analysis:
    duration: float
    bpm: float
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"duration": round(self.duration, 3), "bpm": self.bpm,
                "segments": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(s).items()}
                             for s in self.segments]}


def decode(path: Path, sr: int = SR) -> np.ndarray:
    """Any audio file -> mono float32 at `sr`, via ffmpeg."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy()


def _stft_mag(y: np.ndarray) -> np.ndarray:
    win = np.hanning(N_FFT).astype(np.float32)
    n = 1 + max(0, (len(y) - N_FFT) // HOP)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = np.pad(y, (0, N_FFT))[idx] * win
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)  # (frames, bins)


def frame_features(y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mag = _stft_mag(y)
    power = mag**2
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    # Chroma: fold 55 Hz - 4 kHz into 12 pitch classes.
    ok = (freqs >= 55) & (freqs <= 4000)
    pc = (np.round(12 * np.log2(freqs[ok] / 440.0)) + 9).astype(int) % 12
    chroma = np.zeros((power.shape[0], 12), np.float32)
    for k in range(12):
        chroma[:, k] = power[:, ok][:, pc == k].sum(axis=1)
    chroma = np.log1p(chroma * 100)
    # Tone colour: 24 log-spaced bands 40 Hz - 11 kHz, in dB.
    edges = np.geomspace(40, 11000, 25)
    bands = np.stack([power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for lo, hi in zip(edges[:-1], edges[1:])], 1)
    bands = 10 * np.log10(bands + 1e-10)
    rms_db = 10 * np.log10(power.mean(axis=1) + 1e-12)
    return chroma, bands, rms_db


def _cells(x: np.ndarray, frame_t: np.ndarray, cell: float, n_cells: int) -> np.ndarray:
    idx = np.minimum((frame_t // cell).astype(int), n_cells - 1)
    out = np.zeros((n_cells, x.shape[1]), np.float32)
    cnt = np.bincount(idx, minlength=n_cells)[:, None]
    np.add.at(out, idx, x)
    return out / np.maximum(cnt, 1)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def _novelty(S: np.ndarray, half: int) -> np.ndarray:
    """Foote novelty: slide a checkerboard kernel down the diagonal of the similarity matrix."""
    g = np.exp(-0.5 * (np.linspace(-2, 2, 2 * half)) ** 2)
    k = np.outer(g, g) * np.outer(np.r_[-np.ones(half), np.ones(half)], np.r_[-np.ones(half), np.ones(half)])
    Sp = np.pad(S, half, mode="edge")
    n = S.shape[0]
    nov = np.array([np.sum(Sp[i:i + 2 * half, i:i + 2 * half] * k) for i in range(n)])
    nov -= nov.min()
    return nov / (nov.max() + 1e-9)


def _peaks(nov: np.ndarray, min_gap: int, thresh: float) -> list[int]:
    cand = [i for i in range(1, len(nov) - 1) if nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1] and nov[i] > thresh]
    picked: list[int] = []
    for i in sorted(cand, key=lambda i: -nov[i]):
        if all(abs(i - p) >= min_gap for p in picked):
            picked.append(i)
    return sorted(picked)


def _align_score(S: np.ndarray, a: tuple[int, int], b: tuple[int, int], slack: int) -> float:
    """How well segment b repeats segment a: best mean similarity along a diagonal, allowing a small shift."""
    la, lb = a[1] - a[0], b[1] - b[0]
    n = min(la, lb)
    if n < 2:
        return 0.0
    best = 0.0
    for off in range(-slack, slack + 1):
        i0, j0 = a[0] + max(off, 0), b[0] + max(-off, 0)
        m = min(n - abs(off), S.shape[0] - i0, S.shape[0] - j0)
        if m < 2:
            continue
        best = max(best, float(np.mean(S[np.arange(i0, i0 + m), np.arange(j0, j0 + m)])))
    # A short section matching the start of a long one is only a partial repeat.
    return best * (n / max(la, lb)) ** 0.25


def analyze(path: Path, bpm: float, min_section_bars: int = 4, repeat_threshold: float | None = None) -> Analysis:
    y = decode(path)
    duration = len(y) / SR
    chroma, bands, rms_db = frame_features(y)
    frame_t = (np.arange(chroma.shape[0]) * HOP + N_FFT / 2) / SR
    beat = 60.0 / bpm
    cell = 2 * beat  # half a bar of 4/4
    n_cells = int(np.ceil(duration / cell))
    C = _cells(chroma, frame_t, cell, n_cells)
    B = _cells(bands, frame_t, cell, n_cells)
    R = _cells(rms_db[:, None], frame_t, cell, n_cells)[:, 0]
    B = (B - B.mean(0)) / (B.std(0) + 1e-6)
    C = C - C.mean(1, keepdims=True)
    # Harmony matters most for "is this the same section"; tone colour helps find the edges.
    S_harm = _unit(C) @ _unit(C).T
    S_tone = _unit(B) @ _unit(B).T
    S = 0.6 * S_harm + 0.4 * S_tone

    cells_per_bar = 2
    nov = _novelty(S, half=4 * cells_per_bar)
    bounds = _peaks(nov, min_gap=min_section_bars * cells_per_bar, thresh=0.25)
    # Snap to whole bars, add the ends, drop slivers.
    edges = sorted({0, n_cells, *[int(round(b / cells_per_bar)) * cells_per_bar for b in bounds]})
    edges = [e for i, e in enumerate(edges) if i == 0 or e - edges[i - 1] >= min_section_bars * cells_per_bar or e == n_cells]
    if len(edges) >= 3 and edges[-1] - edges[-2] < min_section_bars * cells_per_bar:
        edges.pop(-2)
    spans = list(zip(edges[:-1], edges[1:]))

    # Smooth along diagonals so whole phrases, not single chords, have to match.
    L = 2 * cells_per_bar
    Sd = np.zeros_like(S)
    for k in range(L):
        Sd[: n_cells - k, : n_cells - k] += S[k:, k:]
    Sd /= L
    if repeat_threshold is None:
        off = Sd[np.triu_indices(n_cells, k=8 * cells_per_bar)]
        repeat_threshold = float(np.percentile(off, 90)) if off.size else 0.8

    segs: list[Segment] = []
    groups: list[int] = []
    for j, (a, b) in enumerate(spans):
        seg = Segment(start=a * cell, end=min(b * cell, duration), loudness_db=float(np.mean(R[a:b])))
        best, best_i = 0.0, None
        for i in range(j):
            if segs[i].repeat_of is not None:
                continue  # compare against first appearances only
            sc = _align_score(Sd, spans[i], (a, b), slack=cells_per_bar)
            if sc > best:
                best, best_i = sc, i
        seg.repeat_score = round(best, 3)
        if best_i is not None and best >= repeat_threshold:
            seg.repeat_of, seg.group, seg.keep = best_i, segs[best_i].group, False
        else:
            seg.group = (max(groups) + 1) if groups else 0
        groups.append(seg.group)
        segs.append(seg)
    return Analysis(duration=duration, bpm=bpm, segments=segs)
