"""FFmpeg steps: splice the kept sections, normalise loudness (two-pass EBU R128), export previews."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def splice_filter(regions: list[tuple[float, float]], xfade: float) -> str:
    """Filter graph that cuts each region out of input 0 and joins them with short crossfades."""
    parts = [f"[0:a]atrim={s:.3f}:{e:.3f},asetpts=PTS-STARTPTS[r{i}]" for i, (s, e) in enumerate(regions)]
    if len(regions) == 1:
        return parts[0].replace("[r0]", "[cut]")
    prev = "r0"
    for i in range(1, len(regions)):
        out = "cut" if i == len(regions) - 1 else f"x{i}"
        parts.append(f"[{prev}][r{i}]acrossfade=d={xfade:.3f}:c1=tri:c2=tri[{out}]")
        prev = out
    return ";".join(parts)


def measure_loudness(src: Path, graph: str | None = None, label: str = "cut") -> dict:
    """Pass 1 of loudnorm: integrated loudness (LUFS), true peak, loudness range."""
    if graph:
        fc = f"{graph};[{label}]loudnorm=print_format=json[m]"
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-filter_complex", fc, "-map", "[m]", "-f", "null", "-"]
    else:
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af", "loudnorm=print_format=json", "-f", "null", "-"]
    err = subprocess.run(cmd, check=True, capture_output=True, text=True).stderr
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S)
    if not m:
        raise RuntimeError(f"loudnorm gave no measurement for {src}")
    return json.loads(m.group(0))


def render(src: Path, dst: Path, regions: list[tuple[float, float]], lufs: float = -14.0, true_peak: float = -1.0,
           xfade: float = 0.25, codec: str = "pcm_s24le", fade_in: float = 0.0, fade_out: float = 0.0,
           extra: list[str] | None = None) -> dict:
    """Cut, join and normalise in one ffmpeg graph. Returns the pass-1 measurement of the spliced audio."""
    graph = splice_filter(regions, xfade)
    m = measure_loudness(src, graph)
    total = sum(e - s for s, e in regions) - xfade * (len(regions) - 1)
    tail = f",afade=t=in:d={fade_in:.3f}" if fade_in > 0 else ""
    tail += f",afade=t=out:st={max(total - fade_out, 0):.3f}:d={fade_out:.3f}" if fade_out > 0 else ""
    ln = (f"loudnorm=I={lufs}:TP={true_peak}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
          f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    fc = f"{graph};[cut]{ln}{tail}[out]"
    dst.parent.mkdir(parents=True, exist_ok=True)
    # loudnorm resamples internally to 192 kHz; put the source rate back.
    sr = probe_rate(src)
    run(["ffmpeg", "-hide_banner", "-y", "-i", str(src), "-filter_complex", fc, "-map", "[out]",
         "-ar", str(sr), "-c:a", codec, *(extra or []), str(dst)])
    return {"input_lufs": float(m["input_i"]), "input_true_peak": float(m["input_tp"]), "seconds": round(total, 2)}


def preview(src: Path, dst: Path, start: float, seconds: float = 30.0, lufs: float = -14.0,
            bitrate: str = "192k") -> dict:
    """Short loudness-matched MP3 for listening and sharing, with a soft fade in and out."""
    end = min(start + seconds, probe_duration(src))
    return render(src, dst, [(start, end)], lufs=lufs, codec="libmp3lame", fade_in=0.5, fade_out=2.0,
                  extra=["-b:a", bitrate])


def probe_rate(src: Path) -> int:
    out = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
               "-of", "csv=p=0", str(src)]).stdout.strip()
    return int(out or 44100)


def probe_duration(src: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)]).stdout)



def _channels(src: Path) -> int:
    out = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
               "-of", "csv=p=0", str(src)]).stdout.strip()
    return int(out or 1)


def make_loop(src: Path, dst: Path, xfade: float = 3.0, codec: str = "pcm_s24le") -> float:
    """Write a loop-ready copy of `src`: fold the last `xfade` seconds over the first, equal-power.

    The result is `xfade` seconds shorter. Its last sample runs straight into the tail's first sample, which
    now sits under the head at the top, so playing it on repeat has no click and no gap. Returns its length.
    """
    import numpy as np

    sr, ch = probe_rate(src), _channels(src)
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-f", "f32le", "-acodec", "pcm_f32le",
                          "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, "<f4").reshape(-1, ch).astype(np.float64)
    x = int(round(xfade * sr))
    if len(y) <= 3 * x:
        raise ValueError(f"{src.name}: {len(y) / sr:.1f}s is too short for a {xfade:g}s loop crossfade")
    t = np.linspace(0.0, np.pi / 2, x, endpoint=False)[:, None]
    head, tail = y[:x], y[-x:]
    out = np.concatenate([head * np.sin(t) + tail * np.cos(t), y[x:-x]])
    peak = np.abs(out).max()
    if peak > 0.98:  # equal-power folds of correlated audio can poke above full scale
        out *= 0.98 / peak
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-",
                    "-c:a", codec, str(dst)], input=out.astype("<f4").tobytes(), check=True)
    return len(out) / sr
