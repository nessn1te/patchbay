"""ACE-Step 1.5 audio backend (GPU).

Runs where ACE-Step is installed (see kaggle/serve_gpu.sh). Imports are lazy so the rest of the
package, and the mock backend, never need torch.

Synth analogy: initialize_service() powers on the synth (slow, ~1 min, done once at start-up);
load_lora() swaps the patch (fast); generate_music() plays it.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from .base import AudioSpec, Backend


class AceStepBackend(Backend):
    name = "acestep"
    kinds = frozenset({"audio"})

    def __init__(self, patch_dir: Path, root: Path, model: str, device: str = "cuda"):
        super().__init__(patch_dir)
        self.root, self.model, self.device = root, model, device
        self._h = self._llm = None
        self._loaded_patch: str | None = None
        self._scale: float | None = None
        self._lock = threading.Lock()  # one take at a time on one GPU

    def warmup(self) -> None:
        if self._h is not None:
            return
        sys.path.insert(0, str(self.root))
        os.chdir(self.root)  # ACE-Step resolves checkpoints relative to its repo
        from acestep.handler import AceStepHandler  # type: ignore
        from acestep.llm_inference import LLMHandler  # type: ignore

        self._h, self._llm = AceStepHandler(), LLMHandler()
        status = self._h.initialize_service(
            project_root=str(self.root), config_path=self.model, device=self.device,
            use_flash_attention=False, compile_model=False, offload_to_cpu=True, offload_dit_to_cpu=False,
        )
        print("[patchbay] ACE-Step ready:", status, flush=True)

    def _set_patch(self, patch: str | None, strength: float) -> None:
        h = self._h
        if patch != self._loaded_patch:
            if self._loaded_patch is not None and hasattr(h, "unload_lora"):
                h.unload_lora()
            if patch is not None:
                print("[patchbay] load patch:", h.load_lora(str(self.patch_path("audio", patch))), flush=True)
            self._loaded_patch, self._scale = patch, None
        if hasattr(h, "set_use_lora"):
            h.set_use_lora(patch is not None)
        if patch is not None and strength != self._scale and hasattr(h, "set_lora_scale"):
            h.set_lora_scale(strength)
            self._scale = strength

    def generate_audio(self, spec: AudioSpec, out_path: Path) -> dict[str, Any]:
        from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

        with self._lock:
            self.warmup()
            self._set_patch(spec.patch, spec.strength)
            params = GenerationParams(
                caption=spec.caption, lyrics=spec.lyrics, instrumental=spec.lyrics.strip() == "[Instrumental]",
                bpm=spec.bpm, keyscale=spec.key or "", duration=spec.duration, inference_steps=spec.steps,
                seed=spec.seed, thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
            )
            config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[spec.seed], audio_format="wav")
            with tempfile.TemporaryDirectory() as tmp:
                r = generate_music(self._h, self._llm, params, config, save_dir=tmp)
                if not r.success or not r.audios:
                    raise RuntimeError(f"ACE-Step failed: {getattr(r, 'error', r)}")
                shutil.move(r.audios[0]["path"], out_path)
        return {"model": self.model, "patch": spec.patch, "strength": spec.strength}

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "gpu": True, "model": self.model, "loaded": self._h is not None,
                "active_patch": self._loaded_patch}
