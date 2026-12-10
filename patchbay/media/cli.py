"""patchbay-media: batch song prep.

    patchbay-media analyze STEMS            draft STEMS/<song>/sections.json from the audio
    patchbay-media prep STEMS OUT           trim to unique sections + normalise + previews + report

STEMS has one folder per song with mix.wav, song.json ({"bpm": ...}) and optionally lyrics.txt.
OUT gets trimmed/<song>.wav, previews/<song>.mp3, report.json and report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import render
from .sections import SECTIONS, hook_start, kept_regions, unique_lyric_blocks, write_plan


def song_dirs(stems: Path, only: list[str] | None) -> list[Path]:
    dirs = sorted(d for d in stems.iterdir() if d.is_dir() and (d / "mix.wav").exists())
    if only:
        wanted = {o.lower() for o in only}
        dirs = [d for d in dirs if d.name.lower() in wanted]
    if not dirs:
        sys.exit(f"No song folders with mix.wav under {stems}")
    return dirs


def cmd_analyze(a: argparse.Namespace) -> None:
    for d in song_dirs(a.stems, a.song):
        plan, written = write_plan(d, force=a.force)
        state = "wrote" if written else "kept hand-edited"
        print(f"{d.name:16s} {state} {SECTIONS}: form {plan['form']}  keep {plan['kept_seconds']:.0f}s "
              f"of {plan['duration']:.0f}s")


def prep_one(d: Path, a: argparse.Namespace) -> dict:
    t0 = time.time()
    plan_path = d / SECTIONS
    if plan_path.exists() and not a.reanalyze:
        plan = json.loads(plan_path.read_text())
    else:
        plan, _ = write_plan(d, force=a.reanalyze)
    src = d / plan.get("audio", "mix.wav")
    regions = kept_regions(plan, a.max_seconds)
    name = d.name.lower()
    trimmed = a.out / "trimmed" / f"{name}.wav"
    r = render.render(src, trimmed, regions, lufs=a.lufs, true_peak=a.true_peak, xfade=a.xfade,
                      fade_out=1.0 if a.max_seconds and plan["kept_seconds"] > a.max_seconds else 0.0)
    after = render.measure_loudness(trimmed)
    hook = hook_start(plan)
    render.preview(src, a.out / "previews" / f"{name}.mp3", hook, a.preview_seconds, lufs=a.lufs)
    lyrics = d / "lyrics.txt"
    row = {
        "song": d.name, "plan": plan.get("source", "auto"), "form": plan["form"],
        "original_seconds": round(plan["duration"], 1), "trimmed_seconds": r["seconds"],
        "regions": regions, "lufs_in": r["input_lufs"], "lufs_out": float(after["input_i"]),
        "true_peak_out": float(after["input_tp"]), "preview_from": round(hook, 1),
        "sung_sections_in_lyrics": unique_lyric_blocks(lyrics.read_text()) if lyrics.exists() else None,
        "unique_sections_found": len({s["group"] for s in plan["segments"]}),
        "seconds_to_process": round(time.time() - t0, 1),
    }
    print(f"{d.name:16s} {row['original_seconds']:5.0f}s -> {row['trimmed_seconds']:5.0f}s  "
          f"{row['lufs_in']:6.1f} -> {row['lufs_out']:6.1f} LUFS  form {row['form']}", flush=True)
    return row


def cmd_prep(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    dirs = song_dirs(a.stems, a.song)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:  # each song is its own ffmpeg chain
        rows = list(pool.map(lambda d: prep_one(d, a), dirs))
    (a.out / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = ["| Song | Form | Length | Trimmed | LUFS in | LUFS out | True peak | Preview from |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['song']} | `{r['form']}` | {r['original_seconds']:.0f}s | {r['trimmed_seconds']:.0f}s | "
                     f"{r['lufs_in']:.1f} | {r['lufs_out']:.1f} | {r['true_peak_out']:.1f} dBTP | {r['preview_from']:.0f}s |")
    total_in = sum(r["original_seconds"] for r in rows)
    total_out = sum(r["trimmed_seconds"] for r in rows)
    lines += ["", f"{len(rows)} songs: {total_in/60:.1f} min in, {total_out/60:.1f} min out "
              f"({100*(1-total_out/total_in):.0f}% less audio). Target {a.lufs} LUFS, {a.true_peak} dBTP."]
    (a.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-1:]))


def cmd_loop(a: argparse.Namespace) -> None:
    files = sorted(p for src in a.src for p in ([src] if src.is_file() else src.glob("*.wav")))
    for f in files:
        secs = render.make_loop(f, a.out / f.name, a.xfade)
        print(f"{f.name:40s} -> {secs:6.1f}s loop", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="patchbay-media", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="draft sections.json for each song")
    an.add_argument("stems", type=Path)
    an.add_argument("--song", nargs="*", help="only these song folders")
    an.add_argument("--force", action="store_true", help="overwrite hand-edited (manual) plans too")
    an.set_defaults(fn=cmd_analyze)

    pr = sub.add_parser("prep", help="trim, normalise and export previews")
    pr.add_argument("stems", type=Path)
    pr.add_argument("out", type=Path)
    pr.add_argument("--song", nargs="*")
    pr.add_argument("--lufs", type=float, default=-14.0, help="target integrated loudness (default -14)")
    pr.add_argument("--true-peak", type=float, default=-1.0)
    pr.add_argument("--max-seconds", type=float, default=None, help="cap trimmed length (e.g. 90 for training)")
    pr.add_argument("--preview-seconds", type=float, default=30.0)
    pr.add_argument("--xfade", type=float, default=0.25, help="crossfade at each splice, seconds")
    pr.add_argument("--reanalyze", action="store_true", help="ignore existing auto plans and re-run analysis")
    pr.add_argument("--jobs", type=int, default=2, help="songs processed in parallel")
    pr.set_defaults(fn=cmd_prep)
    lp = sub.add_parser("loop", help="make loop-ready copies (tail crossfaded into the head)")
    lp.add_argument("src", type=Path, nargs="+", help="wav files or folders of wavs")
    lp.add_argument("--out", type=Path, required=True)
    lp.add_argument("--xfade", type=float, default=3.0, help="seam crossfade, seconds (default 3)")
    lp.set_defaults(fn=cmd_loop)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
