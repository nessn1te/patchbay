"""ComfyUI backend: run a saved ComfyUI workflow as a patchbay patch.

ComfyUI is where workflows get explored (a modular synth you wire by hand). This backend takes one that
works, saved in API format with {{slots}} for the knobs, and serves it through the same API, queue, MCP
tools and A/B page as every other backend. It talks to either:

- a local or self-hosted ComfyUI (default http://127.0.0.1:8188): /prompt, /history/{id}, /view
- Comfy Cloud (PATCHBAY_COMFY_URL=https://cloud.comfy.org + PATCHBAY_COMFY_API_KEY): the same routes
  under /api, with an X-API-Key header. Outputs come back as a redirect to a signed URL, fetched without
  the key.

Patches are the LoRA files ComfyUI already has (models/loras); a patch name is the file name without its
extension. "No patch" plays the same graph with the LoRA at strength 0, which is the bare base model.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .base import Backend, ImageSpec, PatchNotFound

SLOT = "{{%s}}"


def fill(node: Any, values: dict[str, Any]) -> Any:
    """Replace {{slot}} strings in a workflow. A string that is only a slot takes the value's own type."""
    if isinstance(node, dict):
        return {k: fill(v, values) for k, v in node.items() if not k.startswith("_")}
    if isinstance(node, list):
        return [fill(v, values) for v in node]
    if isinstance(node, str):
        for k, v in values.items():
            if node == SLOT % k:
                return v
        for k, v in values.items():
            node = node.replace(SLOT % k, "" if v is None else str(v))
    return node


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):  # hand the 302 back so the API key never goes to the signed URL
        return None


class ComfyBackend(Backend):
    name = "comfy"

    def __init__(self, patch_dir: Path, url: str, api_key: str | None, workflow_dir: Path, checkpoint: str,
                 timeout: float = 600, poll: float = 1.0):
        super().__init__(patch_dir)
        self.url, self.api_key = url.rstrip("/"), api_key
        self.cloud = bool(api_key)
        self.prefix = "/api" if self.cloud else ""
        self.workflow_dir, self.checkpoint = workflow_dir, checkpoint
        self.timeout, self.poll = timeout, poll
        self.kinds = frozenset(k for k in ("image",) if (workflow_dir / f"{k}.json").is_file())
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._loras: list[str] | None = None

    # ---- HTTP ------------------------------------------------------------------------------------
    def _req(self, method: str, path: str, body: dict | None = None, raw: bool = False) -> Any:
        headers = {"content-type": "application/json"} if body is not None else {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + self.prefix + path, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=60) as r:
                payload = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and raw:  # signed output URL: fetch it with no headers
                with urllib.request.urlopen(e.headers["Location"], timeout=120) as r:
                    return r.read()
            detail = e.read().decode(errors="replace")[:500]
            raise RuntimeError(f"ComfyUI {method} {path} -> {e.code}: {detail}") from e
        return payload if raw else json.loads(payload or b"null")

    # ---- patches ---------------------------------------------------------------------------------
    def loras(self, refresh: bool = False) -> list[str]:
        """LoRA files ComfyUI can load, read from the LoraLoader node's options."""
        if self._loras is None or refresh:
            info = self._req("GET", "/object_info/LoraLoader")
            opts = info["LoraLoader"]["input"]["required"]["lora_name"][0]
            self._loras = list(opts) if isinstance(opts, list) else []
        return self._loras

    def list_patches(self, kind: str) -> list[str]:
        if kind not in self.kinds:
            return []
        try:
            return sorted({Path(f).stem for f in self.loras()})
        except Exception:
            return []

    def _lora_file(self, patch: str) -> str:
        for f in self.loras():
            if Path(f).stem == patch:
                return f
        raise PatchNotFound(f"No LoRA {patch!r} in ComfyUI. Available: {self.list_patches('image')}")

    # ---- run -------------------------------------------------------------------------------------
    def warmup(self) -> None:
        self.loras(refresh=True)  # proves the server is reachable (and the key works) at start-up

    def workflow(self, kind: str) -> dict:
        return json.loads((self.workflow_dir / f"{kind}.json").read_text())

    def generate_image(self, spec: ImageSpec, out_path: Path) -> dict[str, Any]:
        if spec.patch:
            lora, strength = self._lora_file(spec.patch), spec.strength
        else:  # base model: same graph, LoRA turned all the way down
            lora, strength = (self.loras() or [""])[0], 0.0
        values = {"prompt": spec.prompt, "negative": spec.negative_prompt or "", "seed": spec.seed,
                  "width": spec.width, "height": spec.height, "steps": spec.steps, "cfg": spec.guidance,
                  "lora": lora, "strength": strength, "checkpoint": self.checkpoint}
        graph = fill(self.workflow("image"), values)
        sent = self._req("POST", "/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
        if sent.get("error") or sent.get("node_errors"):
            raise RuntimeError(f"ComfyUI refused the workflow: {sent.get('error') or sent.get('node_errors')}")
        pid = sent["prompt_id"]
        file = self._wait_for_output(pid)
        q = urllib.parse.urlencode({"filename": file["filename"], "subfolder": file.get("subfolder", ""),
                                    "type": file.get("type", "output")})
        out_path.write_bytes(self._req("GET", f"/view?{q}", raw=True))
        return {"comfy_prompt_id": pid, "lora": lora if spec.patch else None, "strength": strength,
                "workflow": "image.json", "cloud": self.cloud}

    def _wait_for_output(self, pid: str) -> dict:
        end = time.time() + self.timeout
        while time.time() < end:
            hist = self._req("GET", f"/history/{pid}") or {}
            entry = hist.get(pid)
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                    raise RuntimeError(f"ComfyUI run failed: {msgs[-1][1].get('exception_message') if msgs else status}")
                for node_out in (entry.get("outputs") or {}).values():
                    for key in ("images", "gifs"):
                        files = [f for f in node_out.get(key, []) if f.get("type", "output") == "output"]
                        if files:
                            return files[0]
                if status.get("completed"):
                    raise RuntimeError("ComfyUI finished but saved no image (does the workflow end in SaveImage?)")
            time.sleep(self.poll)
        raise TimeoutError(f"ComfyUI took longer than {self.timeout:g}s")

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "gpu": True, "url": self.url, "cloud": self.cloud,
                "workflows": sorted(self.kinds), "checkpoint": self.checkpoint}
