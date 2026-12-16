"""Runtime settings, read from environment variables so the same image runs anywhere."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


@dataclass(frozen=True)
class Settings:
    # mock | acestep | sdxl | comfy, or a mix like acestep+comfy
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
    # ComfyUI backend: a local ComfyUI, or Comfy Cloud (https://cloud.comfy.org) when an API key is set.
    comfy_url: str = field(default_factory=lambda: os.environ.get("PATCHBAY_COMFY_URL", "http://127.0.0.1:8188"))
    comfy_api_key: str | None = field(default_factory=lambda: os.environ.get("PATCHBAY_COMFY_API_KEY") or None)
    comfy_workflows: Path = field(
        default_factory=lambda: _env_path("PATCHBAY_COMFY_WORKFLOWS", str(Path(__file__).parent / "workflows"))
    )
    comfy_checkpoint: str = field(
        default_factory=lambda: os.environ.get("PATCHBAY_COMFY_CHECKPOINT", "sd_xl_base_1.0.safetensors")
    )
    # Optional bed library (patchbay-library build) for the Takes and Map tabs. Holds your music: keep it out of git.
    library_dir: Path | None = field(
        default_factory=lambda: _env_path("PATCHBAY_LIBRARY", "") if os.environ.get("PATCHBAY_LIBRARY") else None
    )
    # Album pieces a bed can be built from (cover mode): plain audio files, asked for by file name. Your music: keep
    # it out of git. kaggle/prep_sources.py makes them (drums and vocals removed, cut to bed length).
    source_dir: Path = field(default_factory=lambda: _env_path("PATCHBAY_SOURCE_DIR", "./sources"))
    # Your own presets (the factory bank lives in patchbay/bank.py).
    presets_file: Path = field(default_factory=lambda: _env_path("PATCHBAY_PRESETS", "./presets/mine.json"))
    max_queue: int = field(default_factory=lambda: int(os.environ.get("PATCHBAY_MAX_QUEUE", "32")))
    max_seconds: float = field(default_factory=lambda: float(os.environ.get("PATCHBAY_MAX_SECONDS", "120")))
    # Optional shared secret. When set, every /v1 call needs header "Authorization: Bearer <token>".
    api_token: str | None = field(default_factory=lambda: os.environ.get("PATCHBAY_API_TOKEN") or None)


def get_settings() -> Settings:
    return Settings()
