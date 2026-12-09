"""SDXL image backend (GPU) for the Fyre character patch. Lazy imports; needs the [image] extra."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .base import Backend, ImageSpec


class SDXLBackend(Backend):
    name = "sdxl"
    kinds = frozenset({"image"})

    def __init__(self, patch_dir: Path, model: str, device: str = "cuda"):
        super().__init__(patch_dir)
        self.model, self.device = model, device
        self._pipe = None
        self._loaded_patch: str | None = None
        self._lock = threading.Lock()

    def warmup(self) -> None:
        if self._pipe is not None:
            return
        import torch  # type: ignore
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline  # type: ignore

        # fp16-safe VAE: the stock SDXL VAE overflows in fp16 (same fix the training notebook uses).
        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        self._pipe = StableDiffusionXLPipeline.from_pretrained(
            self.model, vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
        ).to(self.device)

    def _set_patch(self, patch: str | None, strength: float) -> None:
        if patch != self._loaded_patch:
            if self._loaded_patch is not None:
                self._pipe.unload_lora_weights()
            if patch is not None:
                self._pipe.load_lora_weights(str(self.patch_path("image", patch)), adapter_name="patch")
            self._loaded_patch = patch
        if patch is not None:
            self._pipe.set_adapters(["patch"], adapter_weights=[strength])

    def generate_image(self, spec: ImageSpec, out_path: Path) -> dict[str, Any]:
        import torch  # type: ignore

        with self._lock:
            self.warmup()
            self._set_patch(spec.patch, spec.strength)
            g = torch.Generator(self.device).manual_seed(spec.seed)
            img = self._pipe(
                prompt=spec.prompt, negative_prompt=spec.negative_prompt, width=spec.width, height=spec.height,
                num_inference_steps=spec.steps, guidance_scale=spec.guidance, generator=g,
            ).images[0]
            img.save(out_path)
        return {"model": self.model, "patch": spec.patch, "strength": spec.strength}

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "gpu": True, "model": self.model, "loaded": self._pipe is not None,
                "active_patch": self._loaded_patch}
