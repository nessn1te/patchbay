"""Render loop-ready level beds through the patchbay API: every scene of every level, one seed.

    PATCHBAY_API_URL=http://127.0.0.1:8000 BEDS_SEED=777 BEDS_SECONDS=123 BEDS_XFADE=3 python kaggle/render_beds.py

Raw takes go to $BEDS_OUT/raw, loop-ready copies (tail folded over the head) to $BEDS_OUT/loops.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx

from patchbay.media.render import make_loop

API = os.environ.get("PATCHBAY_API_URL", "http://127.0.0.1:8000")
OUT = Path(os.environ.get("BEDS_OUT", "./beds"))
SEED = int(os.environ.get("BEDS_SEED", "777"))
SECONDS = float(os.environ.get("BEDS_SECONDS", "123"))
XFADE = float(os.environ.get("BEDS_XFADE", "3"))
PATCH = os.environ.get("BEDS_PATCH", "chiron")
LEVELS = [int(x) for x in os.environ.get("BEDS_LEVELS", "1,2,3,4,5,6,7").split(",")]
SCENES = [s.strip() for s in os.environ.get("BEDS_SCENES", "").split(",") if s.strip()]  # empty = all
# Quality grid: every combination of patch strength and diffusion steps (defaults = one take, as trained).
STRENGTHS = [float(x) for x in os.environ.get("BEDS_STRENGTHS", "1.0").split(",")]
STEPS = [int(x) for x in os.environ.get("BEDS_STEPS", "50").split(",")]


def slug(s: str) -> str:
    return s.lower().replace(" ", "-")


def grid_specs(levels: list[dict]) -> list[dict]:
    specs = []
    for lv in levels:
        if lv["level"] not in LEVELS:
            continue
        for scene, strength, steps in ((sc, st, n) for sc in lv["scenes"] for st in STRENGTHS for n in STEPS):
            if SCENES and scene not in SCENES:
                continue
            name = f"L{lv['level']}-{slug(lv['song'])}-{slug(scene)}-s{SEED}"
            if len(STRENGTHS) > 1 or len(STEPS) > 1:
                name += f"-str{int(round(strength * 100))}-n{steps}"
            specs.append({"name": name, "level": lv["level"], "scene": scene, "seed": SEED, "strength": strength,
                          "steps": steps, "seconds": SECONDS, "loop": True})
    return specs


def main() -> None:
    """Grid mode by default; BEDS_BATCH=<file.json> renders a hand-written list instead. Each batch entry:
    {"name", "level", "scene", "seed", "strength"?, "steps"?, "prompt"? (extra words), "seconds"?, "loop"?,
     "source"?, "cover_strength"?, "melody"?}.
    loop=false makes a quick sketch (saved to sketches/, no seam fold). "source" builds the bed from an album
    piece in the server's source folder (kaggle/prep_sources.py), so it keeps the song's chords and melody;
    the take is then as long as the piece."""
    raw, loops, sketches = OUT / "raw", OUT / "loops", OUT / "sketches"
    raw.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=API, timeout=60) as c:
        print("server:", c.get("/healthz").json()["backends"], flush=True)
        batch = os.environ.get("BEDS_BATCH")
        specs = json.loads(Path(batch).read_text()) if batch else grid_specs(c.get("/v1/levels").json())
        jobs = []
        for sp in specs:
            sp = {"strength": 1.0, "steps": 50, "seconds": SECONDS, "loop": True, "prompt": None, **sp}
            done_dir = loops if sp["loop"] else sketches
            if (done_dir / f"{sp['name']}.wav").exists():
                print(f"  {sp['name']}: already rendered, skipping", flush=True)
                continue
            body = {"level": sp["level"], "scene": sp["scene"], "duration": sp["seconds"], "seed": sp["seed"],
                    "patch": PATCH, "strength": sp["strength"], "steps": sp["steps"]}
            if sp["prompt"]:
                body["prompt"] = sp["prompt"]
            for k in ("source", "cover_strength", "melody", "no_tempo"):
                if sp.get(k) is not None:
                    body[k] = sp[k]
            jobs.append((sp, c.post("/v1/beds", json=body).json()))
        print(f"queued {len(jobs)} beds", flush=True)
        report = []
        for sp, job in jobs:
            name = sp["name"]
            while job["state"] in ("queued", "running"):
                time.sleep(3)
                job = c.get(f"/v1/jobs/{job['id']}").json()
            if job["state"] != "done":
                print(f"  {name}: {job['state']} {job.get('error')}", flush=True)
                report.append({"name": name, "state": job["state"], "error": job.get("error")})
                continue
            wav = raw / f"{name}.wav"
            wav.write_bytes(c.get(f"/v1/jobs/{job['id']}/output").content)
            if sp["loop"]:
                secs = make_loop(wav, loops / wav.name, XFADE)
            else:
                sketches.mkdir(parents=True, exist_ok=True)
                (sketches / wav.name).write_bytes(wav.read_bytes())
                secs = sp["seconds"]
            seed_used = job["meta"].get("seed_used", sp["seed"])
            print(f"  {name}  {job.get('seconds_taken')}s GPU  {secs:.1f}s  seed {seed_used}", flush=True)
            report.append({"name": name, "state": "done", "caption": job.get("caption"), "seed_used": seed_used,
                           "strength": sp["strength"], "steps": sp["steps"], "seconds": round(secs, 2),
                           "loop": sp["loop"], "gpu_seconds": job.get("seconds_taken"),
                           **{k: sp[k] for k in ("source", "cover_strength", "melody") if sp.get(k) is not None}})
    (OUT / "beds.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
