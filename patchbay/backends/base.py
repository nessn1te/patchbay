"""The backend interface. A backend is the synth; patches are LoRA folders it can load."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class AudioSpec:
    caption: str
    duration: float
    seed: int
    bpm: int | None = None
    key: str | None = None
    lyrics: str = "[Instrumental]"
    patch: str | None = None
    strength: float = 1.0  # how hard the patch is applied (LoRA scale), like a wet/dry knob
    steps: int = 50
    # Build from a piece of the album instead of from words alone (ACE-Step "cover" mode). The take keeps the
    # source's chords, melody and structure and re-plays them in the patch's sound; its length is the source's.
    source: str | None = None  # absolute path on the server
    cover_strength: float = 0.5  # share of the steps that listen to the source: 1 = stays close, 0 = words only
    melody: float = 0.0          # start from the source itself (cover_noise_strength): 0 = off, 0.1-0.3 holds the tune


@dataclass
class ImageSpec:
    prompt: str
    seed: int
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance: float = 6.0
    negative_prompt: str | None = None
    patch: str | None = None
    strength: float = 1.0


class PatchNotFound(LookupError):
    pass


class Backend(ABC):
    name: str = "base"
    kinds: frozenset[str] = frozenset()

    def __init__(self, patch_dir: Path):
        self.patch_dir = patch_dir

    # Patches live in <patch_dir>/<kind>/<name>/ so audio and image patches never mix.
    def list_patches(self, kind: str) -> list[str]:
        d = self.patch_dir / kind
        return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []

    def patch_path(self, kind: str, name: str) -> Path:
        if "/" in name or "\\" in name or name.startswith("."):
            raise PatchNotFound(f"Bad patch name {name!r}")
        p = self.patch_dir / kind / name
        if not p.is_dir():
            raise PatchNotFound(f"No {kind} patch {name!r}. Available: {self.list_patches(kind) or 'none'}")
        # Side-Step saves a LoKr patch in final/ and a PEFT LoRA in final/adapter/; accept every layout.
        for sub in (p / "final" / "adapter", p / "final"):
            if sub.is_dir():
                return sub
        return p

    def warmup(self) -> None:
        """Load the base model once at start-up (slow on GPU, instant for mock)."""

    def generate_audio(self, spec: AudioSpec, out_path: Path) -> dict[str, Any]:
        raise NotImplementedError(f"{self.name} backend does not make audio")

    def generate_image(self, spec: ImageSpec, out_path: Path) -> dict[str, Any]:
        raise NotImplementedError(f"{self.name} backend does not make images")

    @abstractmethod
    def describe(self) -> dict[str, Any]: ...
