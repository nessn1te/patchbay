"""Runtime settings, read from environment variables so the same image runs anywhere."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


@dataclass(frozen=True)
class Settings:
    # mock | acestep | sdxl | acestep+sdxl
    backend: str = field(default_factory=lambda: os.environ.get("PATCHBAY_BACKEND", "mock"))
    # Where finished WAV/PNG files and job records land.
    output_dir: Path = field(default_factory=lambda: _env_path("PATCHBAY_OUTPUT_DIR", "./outputs"))
    # One sub-folder per patch (LoRA weights). Never committed; mounted read-only in Docker.
    patch_dir: Path = field(default_factory=lambda: _env_path("PATCHBAY_PATCH_DIR", "./patches"))
    # ACE-Step checkout + checkpoints (GPU backend only).
    acestep_root: Path = field(default_factory=lambda: _env_path("PATCHBAY_ACESTEP_ROOT", "/root/ACE-Step-1.5"))
    acestep_model: str = field(default_factory=lambda: os.environ.get("PATCHBAY_ACESTEP_MODEL", "acestep-v15-base"))
    sdxl_model: str = field(
        default_factory=lambda: os.environ.get("PATCHBAY_SDXL_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
    )
    max_queue: int = field(default_factory=lambda: int(os.environ.get("PATCHBAY_MAX_QUEUE", "32")))
    max_seconds: float = field(default_factory=lambda: float(os.environ.get("PATCHBAY_MAX_SECONDS", "120")))
    # Optional shared secret. When set, every /v1 call needs header "Authorization: Bearer <token>".
    api_token: str | None = field(default_factory=lambda: os.environ.get("PATCHBAY_API_TOKEN") or None)


def get_settings() -> Settings:
    return Settings()
