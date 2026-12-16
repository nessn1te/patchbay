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


NAN_RETRIES = int(os.environ.get("PATCHBAY_NAN_RETRIES", "3"))
DTYPE = os.environ.get("PATCHBAY_ACESTEP_DTYPE", "auto")  # "float32" to stop fp16 NaNs on T4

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
        if DTYPE == "float32":
            self._force_float32()
        print("[patchbay] ACE-Step ready:", status, flush=True)

    def _force_float32(self) -> None:
        """ACE-Step picks float16 on GPUs without bfloat16 (T4, P100). Long takes through a strong patch then
        overflow to NaN on most seeds. Full precision is slower but stable, and keeps the seed's sound."""
        import torch

        h = self._h
        h.dtype = torch.float32
        cast = [n for n, m in vars(h).items() if isinstance(m, torch.nn.Module) and m.float() is not None]
        # Plain tensors made at start-up in float16 too, e.g. silence_latent, which the cover task's tokenizer
        # pads the source with. Left in float16 it crashes cover takes ("c10::Half != float").
        for n, t in list(vars(h).items()):
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype != torch.float32:
                setattr(h, n, t.float())
                cast.append(n)
        print("[patchbay] float32:", ", ".join(cast), flush=True)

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
            # On a T4 in fp16, some seeds produce NaN/Inf latents. Retrying with a nearby seed fixes it,
            # so try a few and report which seed was actually used.
            last = None
            for seed in range(spec.seed, spec.seed + 1 + NAN_RETRIES):
                params = GenerationParams(
                    caption=spec.caption, lyrics=spec.lyrics, instrumental=spec.lyrics.strip() == "[Instrumental]",
                    bpm=spec.bpm, keyscale=spec.key or "", duration=spec.duration, inference_steps=spec.steps,
                    seed=seed, thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
                    **self._cover_args(spec),
                )
                config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
                with tempfile.TemporaryDirectory() as tmp:
                    r = generate_music(self._h, self._llm, params, config, save_dir=tmp)
                    if r.success and r.audios:
                        shutil.move(r.audios[0]["path"], out_path)
                        break
                    last = str(getattr(r, "error", r))
                    if "nan" not in last.lower():
                        raise RuntimeError(f"ACE-Step failed: {last}")
                    print(f"[patchbay] seed {seed}: NaN/Inf latents, retrying", flush=True)
            else:
                raise RuntimeError(f"ACE-Step failed after {NAN_RETRIES + 1} seeds: {last}")
        meta = {"model": self.model, "patch": spec.patch, "strength": spec.strength,
                "seed_used": seed, "nan_retries": seed - spec.seed}
        if spec.source:
            meta.update(source=Path(spec.source).name, cover_strength=spec.cover_strength, melody=spec.melody)
        return meta

    @staticmethod
    def _cover_args(spec: AudioSpec) -> dict[str, Any]:
        """Words-only takes need nothing extra. A take built from album audio runs ACE-Step's cover task: the
        source is turned into the model's own musical code (melody, chords, rhythm, arrangement) and the patch
        re-plays it. ACE-Step locks the length to the source, so cut the source to the bed length first."""
        if not spec.source:
            return {}
        return {"task_type": "cover", "src_audio": spec.source,
                "audio_cover_strength": spec.cover_strength, "cover_noise_strength": spec.melody}

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "gpu": True, "model": self.model, "loaded": self._h is not None,
                "active_patch": self._loaded_patch}
