"""Request/response shapes shared by the API, the queue and the MCP server."""
from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class JobState(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"


class BedRequest(BaseModel):
    """Ask for a sonic bed. Give a level (and optionally a scene), a free prompt, or both."""

    level: int | None = Field(None, ge=1, le=7, description="Killing Chiron level 1-7; sets tempo, key and wording.")
    scene: str | None = Field(None, max_length=60, description="Place inside the level, e.g. 'rooftop'.")
    prompt: str | None = Field(None, max_length=400, description="Extra words, or the whole caption if no level.")
    bpm: int | None = Field(None, ge=40, le=220)
    key: str | None = Field(None, max_length=20, description="e.g. 'A minor'")
    duration: float = Field(30.0, gt=0, le=240, description="Seconds of audio.")
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    patch: str | None = Field("chiron", max_length=64, description="LoRA patch name, or null for the bare base model.")
    strength: float = Field(1.0, ge=0, le=2, description="Patch amount (LoRA scale). 0 = base sound, 1 = as trained.")
    steps: int = Field(50, ge=1, le=200, description="Diffusion steps (GPU backend).")
    source: str | None = Field(None, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9._ -]*$",
                               description="Build from this album piece (a file in the server's source folder) "
                                           "instead of from words alone. The take keeps its chords and melody.")
    cover_strength: float = Field(0.5, ge=0, le=1, description="How closely a source-built take follows the "
                                                                "source: 1 = close, 0 = words only.")
    melody: float = Field(0.0, ge=0, le=1, description="Hold the source's tune harder (0 = off; 0.1-0.3 suggested).")
    preset: str | None = Field(None, max_length=80, description="A preset id or name from /v1/presets. Adds its words; "
                               "sets strength and steps unless you pass them.")

    @model_validator(mode="after")
    def _need_something(self) -> "BedRequest":
        if self.level is None and not self.prompt and not self.preset:
            raise ValueError("Give a level, a prompt, or both.")
        return self


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=400)
    negative_prompt: str | None = Field(None, max_length=400)
    width: int = Field(1024, ge=256, le=1536)
    height: int = Field(1024, ge=256, le=1536)
    steps: int = Field(30, ge=1, le=100)
    guidance: float = Field(6.0, ge=0, le=20)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    patch: str | None = Field("fyre", max_length=64)
    strength: float = Field(1.0, ge=0, le=2)


class PickRequest(BaseModel):
    take: str = Field(min_length=1, max_length=64, description="Take id from the library, e.g. s101")


class Job(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: Literal["audio", "image"]
    state: JobState = JobState.queued
    request: dict[str, Any]
    caption: str | None = None
    created_at: float = Field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    output_file: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    position: int | None = None  # place in line while queued

    def public(self, base_url: str = "") -> dict[str, Any]:
        d = self.model_dump(mode="json", exclude={"output_file"})
        d["output_url"] = f"{base_url}/v1/jobs/{self.id}/output" if self.state == JobState.done else None
        if self.started_at and self.finished_at:
            d["seconds_taken"] = round(self.finished_at - self.started_at, 2)
        return d


class PresetIn(BaseModel):
    """Save your own preset (bank "Mine"). Same name replaces it."""

    name: str = Field(min_length=1, max_length=60)
    type: str = Field("Mine", max_length=30)
    tags: list[str] = Field(default_factory=list, max_length=12)
    words: str = Field("", max_length=300)
    strength: float = Field(0.8, ge=0, le=2)
    steps: int = Field(50, ge=1, le=200)
