"""HTTP API. Apps (a game build tool, a web UI, the MCP server) talk to the models through this.

    POST /v1/beds            queue a sonic bed            -> 202 {job}
    POST /v1/beds/ab         queue base vs patch, same seed -> 202 {base, patch}
    POST /v1/images          queue a character image      -> 202 {job}
    GET  /v1/jobs/{id}       poll a job
    GET  /v1/jobs/{id}/output  download the WAV/PNG
    DELETE /v1/jobs/{id}     cancel a queued job
    GET  /v1/presets         preset browser (factory bank + yours); POST saves one of yours, DELETE removes it
    GET  /v1/sources         album pieces a bed can be built from ("source" on /v1/beds keeps their chords and melody)
    POST /v1/beds/preview    show the caption, tempo and key a bed request would use (queues nothing)
    GET  /v1/jobs, /v1/levels, /v1/patches, /healthz
    GET  /v1/library         the bed library (scenes, original, takes, pick, zone maps) if PATCHBAY_LIBRARY is set
    PUT  /v1/library/scenes/{id}/pick  mark your favorite take for a scene (saved in the library's picks.json)
    POST /v1/library/scenes/{id}/send-to-game  write a take over the game's bed file (old one backed up)
    GET  /v1/library/files/{path}  a library file (MP3, map picture)
    GET  /                   the web UI (patchbay/web/index.html)
"""
from __future__ import annotations

import asyncio
import json
import random
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from . import __version__
from .backends import AudioSpec, ImageSpec, build_backends
from .config import Settings, get_settings
from .jobs import JobQueue, QueueFull
from .models import BedRequest, ImageRequest, PickRequest, PresetIn
from . import bank
from .library import MEDIA, Library
from .presets import LEVELS, get_level

WEB_UI = Path(__file__).parent / "web" / "index.html"


def source_path(name: str, source_dir: Path) -> Path:
    """An album piece from the server's source folder, by file name only (no paths)."""
    p = (source_dir / name).resolve()
    if p.parent != source_dir.resolve() or not p.is_file():
        have = sorted(f.name for f in source_dir.iterdir() if f.is_file()) if source_dir.is_dir() else []
        raise HTTPException(404, f"No source {name!r}. Available: {have or 'none'}")
    return p


def load_mine(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return []


def apply_preset(req: BedRequest, mine: list[dict]) -> BedRequest:
    """A preset is a starting point: its words go after yours, its knobs fill in what you didn't set."""
    if not req.preset:
        return req
    p = bank.find(req.preset, mine)
    if p is None:
        raise HTTPException(404, f"No preset {req.preset!r}. See /v1/presets.")
    upd: dict = {"prompt": ", ".join(x for x in (req.prompt, p["words"]) if x) or None}
    for k in ("strength", "steps"):
        if k not in req.model_fields_set:
            upd[k] = p[k]
    return req.model_copy(update=upd)


def bed_spec(req: BedRequest, max_seconds: float, source_dir: Path | None = None,
             mine: list[dict] | None = None) -> tuple[AudioSpec, str]:
    """Turn a request into what the model plays: the caption plus tempo, key and seed (and the album piece to
    build from, if any)."""
    req = apply_preset(req, mine or [])
    if req.duration > max_seconds:
        raise HTTPException(422, f"duration is capped at {max_seconds:g}s on this server")
    bpm, key = req.bpm, req.key
    if req.level is not None:
        lvl = get_level(req.level)
        caption = lvl.caption(req.scene, req.prompt)
        bpm, key = bpm or lvl.bpm, key or lvl.key
    else:
        caption = req.prompt or ""
    seed = req.seed if req.seed is not None else random.randrange(2**31)
    spec = AudioSpec(caption=caption, duration=req.duration, seed=seed, bpm=bpm, key=key,
                     patch=req.patch, strength=req.strength, steps=req.steps)
    if req.source:
        spec.source = str(source_path(req.source, source_dir or Path("./sources")))
        spec.cover_strength, spec.melody = req.cover_strength, req.melody
    return spec, caption


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        backends = build_backends(s)
        app.state.backends = backends
        app.state.queue = JobQueue(backends, s.output_dir, s.max_queue)
        app.state.warm = False
        app.state.warm_error = None

        async def warm() -> None:  # power the synth on without blocking start-up
            try:
                for b in set(backends.values()):
                    await asyncio.to_thread(b.warmup)
                app.state.warm = True
            except Exception as e:  # surface it on /healthz instead of dying silently
                app.state.warm_error = f"{type(e).__name__}: {e}"
                traceback.print_exc()

        warm_task = asyncio.create_task(warm())
        app.state.queue.start()
        yield
        warm_task.cancel()
        await app.state.queue.stop()

    app = FastAPI(title="patchbay", version=__version__, lifespan=lifespan,
                  description="Serve LoRA patches (audio beds, character images) through a job queue.")

    def auth(request: Request) -> None:
        if s.api_token and request.headers.get("authorization") != f"Bearer {s.api_token}":
            raise HTTPException(401, "Missing or wrong bearer token")

    def q(request: Request) -> JobQueue:
        return request.app.state.queue

    def base_url(request: Request) -> str:
        return str(request.base_url).rstrip("/")

    def submit(request: Request, kind: str, body: dict, spec: Any, caption: str | None) -> dict:
        backend = request.app.state.backends.get(kind)
        if backend is None:
            raise HTTPException(503, f"No {kind} backend running here (PATCHBAY_BACKEND={s.backend})")
        if spec.patch and spec.patch not in backend.list_patches(kind):
            raise HTTPException(404, f"No {kind} patch {spec.patch!r}. Available: {backend.list_patches(kind)}")
        try:
            job = q(request).submit(kind, body, spec, caption)
        except QueueFull as e:
            raise HTTPException(429, str(e)) from e
        return job.public(base_url(request))

    @app.get("/", include_in_schema=False)
    def web_ui() -> HTMLResponse:
        """The web front end: pick a patch, describe the take, generate, compare base vs patch."""
        return HTMLResponse(WEB_UI.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def healthz(request: Request) -> dict:
        return {"ok": request.app.state.warm_error is None, "version": __version__, "warm": request.app.state.warm,
                "warm_error": request.app.state.warm_error,
                "queue_depth": q(request).depth,
                "backends": {k: b.describe() for k, b in request.app.state.backends.items()}}

    @app.get("/v1/levels", dependencies=[Depends(auth)])
    def levels() -> list[dict]:
        return [{"level": l.number, "song": l.song, "bpm": l.bpm, "key": l.key, "scenes": list(l.scenes),
                 "example_caption": l.caption(l.scenes[0])} for l in LEVELS.values()]

    @app.get("/v1/patches", dependencies=[Depends(auth)])
    def patches(request: Request) -> dict:
        return {kind: b.list_patches(kind) for kind, b in request.app.state.backends.items()}

    @app.get("/v1/presets", dependencies=[Depends(auth)])
    def presets() -> dict:
        """The preset browser: factory bank plus your own, with the types and tags to filter by."""
        mine = load_mine(s.presets_file)
        allp = mine + bank.factory()
        return {"types": list(bank.TYPES), "tags": sorted({t for p in allp for t in p["tags"]}), "presets": allp}

    @app.post("/v1/presets", status_code=201, dependencies=[Depends(auth)])
    def save_preset(p: PresetIn) -> dict:
        mine = [m for m in load_mine(s.presets_file) if m["name"].lower() != p.name.lower()]
        new = {**p.model_dump(), "bank": "Mine", "id": "mine:" + p.name.lower().replace(" ", "-")}
        new["tags"] = [t.strip().lower() for t in p.tags if t.strip()]
        s.presets_file.parent.mkdir(parents=True, exist_ok=True)
        s.presets_file.write_text(json.dumps([new] + mine, indent=1) + "\n")
        return new

    @app.delete("/v1/presets/{preset_id}", dependencies=[Depends(auth)])
    def delete_preset(preset_id: str) -> dict:
        mine = load_mine(s.presets_file)
        keep = [m for m in mine if m["id"] != preset_id]
        if len(keep) == len(mine):
            raise HTTPException(404, "Only your own presets can be deleted")
        s.presets_file.write_text(json.dumps(keep, indent=1) + "\n")
        return {"deleted": preset_id}

    @app.get("/v1/sources", dependencies=[Depends(auth)])
    def sources() -> list[str]:
        """Album pieces a bed can be built from (pass one as "source")."""
        d = s.source_dir
        return sorted(f.name for f in d.iterdir() if f.is_file() and not f.name.startswith(".")) if d.is_dir() else []

    @app.post("/v1/beds", status_code=202, dependencies=[Depends(auth)])
    def make_bed(req: BedRequest, request: Request) -> dict:
        spec, caption = bed_spec(req, s.max_seconds, s.source_dir, load_mine(s.presets_file))
        return submit(request, "audio", req.model_dump(), spec, caption)

    @app.post("/v1/beds/preview", dependencies=[Depends(auth)])
    def preview_bed(req: BedRequest) -> dict:
        """What the model would be told, without queueing anything (the UI shows this live)."""
        spec, caption = bed_spec(req.model_copy(update={"seed": req.seed or 0}), s.max_seconds, s.source_dir, load_mine(s.presets_file))
        return {"caption": caption, "bpm": spec.bpm, "key": spec.key, "max_seconds": s.max_seconds}

    @app.post("/v1/beds/ab", status_code=202, dependencies=[Depends(auth)])
    def make_bed_ab(req: BedRequest, request: Request) -> dict:
        """Same caption and seed through the bare synth and through the patch, so you hear only the patch."""
        if not req.patch:
            raise HTTPException(422, "Name the patch to compare against the base model")
        spec, caption = bed_spec(req, s.max_seconds, s.source_dir, load_mine(s.presets_file))
        patched = submit(request, "audio", req.model_dump(), spec, caption)
        base_req = req.model_copy(update={"patch": None, "seed": spec.seed})
        base_spec, _ = bed_spec(base_req, s.max_seconds, s.source_dir, load_mine(s.presets_file))
        base = submit(request, "audio", base_req.model_dump(), base_spec, caption)
        return {"seed": spec.seed, "caption": caption, "base": base, "patch": patched}

    @app.post("/v1/images", status_code=202, dependencies=[Depends(auth)])
    def make_image(req: ImageRequest, request: Request) -> dict:
        seed = req.seed if req.seed is not None else random.randrange(2**31)
        spec = ImageSpec(prompt=req.prompt, seed=seed, width=req.width, height=req.height, steps=req.steps,
                         guidance=req.guidance, negative_prompt=req.negative_prompt, patch=req.patch,
                         strength=req.strength)
        return submit(request, "image", req.model_dump(), spec, req.prompt)

    @app.get("/v1/jobs", dependencies=[Depends(auth)])
    def list_jobs(request: Request, limit: int = 50) -> list[dict]:
        return [j.public(base_url(request)) for j in q(request).list(min(max(limit, 1), 500))]

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(auth)])
    def get_job(job_id: str, request: Request) -> dict:
        if job_id not in q(request).jobs:
            raise HTTPException(404, "No such job")
        return q(request).view(job_id).public(base_url(request))

    @app.delete("/v1/jobs/{job_id}", dependencies=[Depends(auth)])
    def cancel_job(job_id: str, request: Request) -> dict:
        if job_id not in q(request).jobs:
            raise HTTPException(404, "No such job")
        return q(request).cancel(job_id).public(base_url(request))

    @app.get("/v1/jobs/{job_id}/output", dependencies=[Depends(auth)])
    def job_output(job_id: str, request: Request) -> FileResponse:
        if job_id not in q(request).jobs:
            raise HTTPException(404, "No such job")
        path = q(request).output_path(job_id)
        if path is None or not path.exists():
            raise HTTPException(409, f"Job is {q(request).jobs[job_id].state.value}, no output yet")
        media = "audio/wav" if path.suffix == ".wav" else "image/png"
        return FileResponse(path, media_type=media, filename=f"{job_id}{path.suffix}")

    library = Library(s.library_dir) if s.library_dir else None

    @app.get("/v1/library", dependencies=[Depends(auth)])
    def get_library() -> dict:
        if library is None or not library.exists:
            raise HTTPException(404, "No bed library on this server. Build one with `patchbay-library` "
                                     "and start the API with PATCHBAY_LIBRARY=<folder>.")
        return library.load()

    @app.put("/v1/library/scenes/{scene_id}/pick", dependencies=[Depends(auth)])
    def set_pick(scene_id: str, body: PickRequest) -> dict:
        if library is None or not library.exists:
            raise HTTPException(404, "No bed library on this server")
        try:
            library.set_pick(scene_id, body.take)
        except KeyError:
            raise HTTPException(404, f"No take {body.take!r} in scene {scene_id!r}") from None
        return {"scene": scene_id, "pick": body.take}

    @app.post("/v1/library/scenes/{scene_id}/send-to-game", dependencies=[Depends(auth)])
    def send_to_game(scene_id: str, body: PickRequest) -> dict:
        if library is None or not library.exists:
            raise HTTPException(404, "No bed library on this server")
        try:
            return library.send_to_game(scene_id, body.take)
        except KeyError:
            raise HTTPException(404, f"No take {body.take!r} in scene {scene_id!r}") from None
        except (ValueError, ImportError) as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/v1/library/files/{rel:path}", dependencies=[Depends(auth)])
    def library_file(rel: str) -> FileResponse:
        p = library.file(rel) if library else None
        if p is None:
            raise HTTPException(404, "No such library file")
        return FileResponse(p, media_type=MEDIA[p.suffix.lower()])

    return app


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Run the patchbay API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(create_app(), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
