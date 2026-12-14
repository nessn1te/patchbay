"""Pick backends from PATCHBAY_BACKEND. Returns one backend per output kind ("audio", "image")."""
from __future__ import annotations

from ..config import Settings
from .base import AudioSpec, Backend, ImageSpec, PatchNotFound

__all__ = ["AudioSpec", "Backend", "ImageSpec", "PatchNotFound", "build_backends"]


def build_backends(s: Settings) -> dict[str, Backend]:
    names = [n.strip() for n in s.backend.split("+") if n.strip()]
    out: dict[str, Backend] = {}
    for n in names:
        if n == "mock":
            from .mock import MockBackend

            b: Backend = MockBackend(s.patch_dir)
        elif n == "acestep":
            from .acestep import AceStepBackend

            b = AceStepBackend(s.patch_dir, s.acestep_root, s.acestep_model)
        elif n == "sdxl":
            from .sdxl import SDXLBackend

            b = SDXLBackend(s.patch_dir, s.sdxl_model)
        elif n == "comfy":
            from .comfy import ComfyBackend

            b = ComfyBackend(s.patch_dir, s.comfy_url, s.comfy_api_key, s.comfy_workflows, s.comfy_checkpoint)
        else:
            raise ValueError(f"Unknown backend {n!r}; use mock, acestep, sdxl, comfy or e.g. acestep+comfy")
        for kind in b.kinds:
            out.setdefault(kind, b)
    return out
