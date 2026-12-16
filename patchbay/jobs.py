"""A small in-process job queue.

Generation takes seconds to minutes on a GPU, so HTTP requests never wait for it. A request becomes a
job, the job waits in line, and one worker plays jobs through the model one at a time (a free T4 has
room for one model run at once). Like a sampler with a pattern list: you queue takes, it plays them
in order, and you pick up the takes when they're done.

Job records are written to disk, so finished takes survive a restart.
"""
from __future__ import annotations

import asyncio
import json
import time
import traceback
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Union

from .backends import AudioSpec, Backend, ImageSpec
from .models import Job, JobState
from .storage import Store, build_recipe, write_local_recipe

Spec = Union[AudioSpec, ImageSpec]


class QueueFull(RuntimeError):
    pass


class JobQueue:
    def __init__(self, backends: dict[str, Backend], output_dir: Path, max_queue: int = 32,
                 store: Store | None | str = "env"):
        self.backends = backends
        # Optional R2/S3 upload of every finished take (off unless PATCHBAY_R2_BUCKET is set).
        self.store = Store.from_env() if store == "env" else store
        self.output_dir = output_dir
        self.jobs_dir = output_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.max_queue = max_queue
        self.jobs: dict[str, Job] = {}
        self._specs: dict[str, Spec] = {}
        self._line: deque[str] = deque()
        self._wake = asyncio.Event()
        self._worker: asyncio.Task | None = None
        self._load()

    # ---- persistence -------------------------------------------------------------------------
    def _load(self) -> None:
        for f in sorted(self.jobs_dir.glob("*.json")):
            try:
                job = Job.model_validate_json(f.read_text())
            except ValueError:
                continue
            if job.state in (JobState.queued, JobState.running):  # interrupted by a restart
                job.state, job.error = JobState.failed, "Server restarted before this job finished."
                self._save(job)
            self.jobs[job.id] = job

    def _save(self, job: Job) -> None:
        tmp = self.jobs_dir / f"{job.id}.json.tmp"
        tmp.write_text(job.model_dump_json(indent=2))
        tmp.replace(self.jobs_dir / f"{job.id}.json")

    # ---- public API --------------------------------------------------------------------------
    def submit(self, kind: str, request: dict, spec: Spec, caption: str | None = None) -> Job:
        if kind not in self.backends:
            raise ValueError(f"This server has no {kind} backend (running: {sorted(self.backends)}).")
        if len(self._line) >= self.max_queue:
            raise QueueFull(f"Queue is full ({self.max_queue} jobs). Try again shortly.")
        job = Job(kind=kind, request=request, caption=caption)
        self.jobs[job.id] = job
        self._specs[job.id] = spec
        self._line.append(job.id)
        self._save(job)
        self._wake.set()
        return self.view(job.id)

    def view(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        job.position = self._line.index(job_id) + 1 if job.state == JobState.queued and job_id in self._line else None
        return job

    def list(self, limit: int = 50) -> list[Job]:
        return [self.view(j.id) for j in sorted(self.jobs.values(), key=lambda j: -j.created_at)[:limit]]

    def cancel(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        if job.state == JobState.queued:
            self._line.remove(job_id)
            job.state, job.finished_at = JobState.cancelled, time.time()
            self._specs.pop(job_id, None)
            self._save(job)
        return self.view(job_id)

    def output_path(self, job_id: str) -> Path | None:
        job = self.jobs[job_id]
        return Path(job.output_file) if job.output_file and job.state == JobState.done else None

    @property
    def depth(self) -> int:
        return len(self._line)

    # ---- worker ------------------------------------------------------------------------------
    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="patchbay-worker")

    async def stop(self) -> None:
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    async def drain(self, timeout: float = 60) -> None:
        """Wait until the line is empty and nothing is running (used by tests and the CLI demo)."""
        end = time.time() + timeout
        while self._line or any(j.state == JobState.running for j in self.jobs.values()):
            if time.time() > end:
                raise TimeoutError("queue did not drain")
            await asyncio.sleep(0.05)

    async def _run(self) -> None:
        while True:
            if not self._line:
                self._wake.clear()
                await self._wake.wait()
                continue
            job_id = self._line.popleft()
            job, spec = self.jobs[job_id], self._specs.pop(job_id)
            job.state, job.started_at = JobState.running, time.time()
            self._save(job)
            ext = "wav" if job.kind == "audio" else "png"
            out = self.output_dir / job.kind / f"{job.id}.{ext}"
            out.parent.mkdir(parents=True, exist_ok=True)
            backend = self.backends[job.kind]
            try:
                fn = backend.generate_audio if job.kind == "audio" else backend.generate_image
                job.meta = await asyncio.to_thread(fn, spec, out)
                job.meta["spec"] = asdict(spec)
                job.output_file, job.finished_at = str(out), time.time()
                await self._archive(job, spec, backend, out)  # recipe + optional upload, before "done"
                job.state = JobState.done
            except Exception as e:  # report the failure on the job instead of killing the worker
                job.state, job.error = JobState.failed, f"{type(e).__name__}: {e}"
                traceback.print_exc()
            job.finished_at = job.finished_at or time.time()
            self._save(job)

    async def _archive(self, job: Job, spec: Spec, backend: Backend, out: Path) -> None:
        """Write the take's recipe JSON beside it and, when storage is on, upload both. Never fails the job."""
        try:
            recipe = build_recipe(job, spec, backend)
            write_local_recipe(out, recipe)
            if self.store is not None:
                job.meta["storage"] = await asyncio.to_thread(self.store.put_take, out, recipe)
        except Exception as e:
            job.meta["storage"] = {"error": f"{type(e).__name__}: {e}"}
            traceback.print_exc()
