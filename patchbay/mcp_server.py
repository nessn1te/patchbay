"""MCP server: the patchbay API as tools an AI agent can call.

The API is the synth in the rack; this is the controller an agent plays it with. An agent can say
"make a bed for level 3, rooftop" and get a WAV back, without knowing about queues or HTTP.

Run it for a desktop agent (stdio):    patchbay-mcp
Run it as a network service:            patchbay-mcp --http --port 8001
Point it at an API:                      PATCHBAY_API_URL=http://localhost:8000
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

logging.getLogger("httpx").setLevel(logging.WARNING)

INSTRUCTIONS = """Tools for making music beds and character images with Ness Nite's custom LoRA patches.
- A 'bed' is a loopable instrumental for a Killing Chiron level. Levels 1-7 each have a song, tempo,
  key and scenes; call list_levels first if you don't know them.
- 'patch' is the LoRA (the trained sound). patch=None plays the bare base model. compare_patch makes
  both with the same seed so the difference is only the patch.
- Generation is queued. Tools wait up to wait_seconds; if a job is still running, poll job_status."""


def build_server(api_url: str | None = None, token: str | None = None, save_dir: str | Path | None = None,
                 transport: httpx.AsyncBaseTransport | None = None) -> MCPServer:
    api_url = (api_url or os.environ.get("PATCHBAY_API_URL", "http://127.0.0.1:8000")).rstrip("/")
    token = token or os.environ.get("PATCHBAY_API_TOKEN")
    save = Path(save_dir or os.environ.get("PATCHBAY_MCP_SAVE_DIR", "./patchbay-takes")).expanduser()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    mcp = MCPServer("patchbay", instructions=INSTRUCTIONS)

    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=api_url, headers=headers, timeout=30, transport=transport)

    async def call(method: str, path: str, **kw: Any) -> Any:
        try:
            async with client() as c:
                r = await c.request(method, path, **kw)
        except httpx.HTTPError as e:
            raise ToolError(f"Can't reach the patchbay API at {api_url} ({e}). Is it running?") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ToolError(f"patchbay API {r.status_code}: {detail}")
        return r.json()

    async def finish(job: dict, wait_seconds: float) -> dict:
        """Wait for a job, then save its output locally so the agent can hand the file to a person."""
        end = time.monotonic() + wait_seconds
        while job["state"] in ("queued", "running") and time.monotonic() < end:
            await asyncio.sleep(1.0)
            job = await call("GET", f"/v1/jobs/{job['id']}")
        if job["state"] == "done":
            async with client() as c:
                r = await c.get(f"/v1/jobs/{job['id']}/output")
                r.raise_for_status()
            ext = ".wav" if job["kind"] == "audio" else ".png"
            save.mkdir(parents=True, exist_ok=True)
            label = (job["request"].get("patch") or "base")
            path = save / f"{job['id']}-{label}{ext}"
            path.write_bytes(r.content)
            job["saved_to"] = str(path.resolve())
        elif job["state"] in ("queued", "running"):
            job["note"] = "Still in the queue. Call job_status with this id later."
        return {k: job.get(k) for k in ("id", "kind", "state", "caption", "position", "seconds_taken",
                                         "output_url", "saved_to", "error", "note")} | {
            "seed": job.get("meta", {}).get("spec", {}).get("seed", job["request"].get("seed")),
            "patch": job["request"].get("patch")}

    @mcp.tool()
    async def list_levels() -> list[dict]:
        """List Killing Chiron levels with their song, tempo, key and scene names."""
        return await call("GET", "/v1/levels")

    @mcp.tool()
    async def list_patches() -> dict:
        """List the LoRA patches the server can load, by kind (audio, image)."""
        return await call("GET", "/v1/patches")

    @mcp.tool()
    async def make_bed(level: int | None = None, scene: str | None = None, prompt: str | None = None,
                       duration: float = 30, seed: int | None = None, patch: str | None = "chiron",
                       strength: float | None = None, preset: str | None = None, wait_seconds: float = 180) -> dict:
        """Make a loopable instrumental bed. Example: level=3, scene="rooftop", preset="Snow Hush".
        prompt adds words to the caption (or is the whole caption when no level is given).
        preset is a name or id from list_presets: it adds its words and sets strength unless you pass one.
        strength is how hard the patch is applied: 0 = base sound, 1 = as trained (default 1, or the preset's).
        Returns the job, with saved_to = local WAV path when it finished in time."""
        body = {"level": level, "scene": scene, "prompt": prompt, "duration": duration, "seed": seed,
                "patch": patch, "strength": strength, "preset": preset}
        job = await call("POST", "/v1/beds", json={k: v for k, v in body.items() if v is not None or k == "patch"})
        return await finish(job, wait_seconds)

    @mcp.tool()
    async def list_presets(type: str | None = None, tag: str | None = None, search: str | None = None) -> list[dict]:
        """Browse bed presets (like a synth's patch browser). Filter by type (Calm, Chase, Dread...),
        a character tag (drone, pulsing, glassy...) or a search word. Pass a preset's name to make_bed."""
        b = await call("GET", "/v1/presets")
        q = (search or "").lower()
        return [p for p in b["presets"] if (not type or p["type"].lower() == type.lower())
                and (not tag or tag.lower() in p["tags"])
                and (not q or q in " ".join([p["name"], p["type"], p["words"], *p["tags"]]).lower())]

    @mcp.tool()
    async def compare_patch(level: int | None = None, scene: str | None = None, prompt: str | None = None,
                            duration: float = 30, seed: int | None = None, patch: str = "chiron",
                            wait_seconds: float = 300) -> dict:
        """A/B test: the same caption and seed through the base model and through the patch.
        Use it to hear what the LoRA actually changed."""
        body = {"level": level, "scene": scene, "prompt": prompt, "duration": duration, "seed": seed, "patch": patch}
        pair = await call("POST", "/v1/beds/ab", json={k: v for k, v in body.items() if v is not None})
        base, patched = await asyncio.gather(finish(pair["base"], wait_seconds), finish(pair["patch"], wait_seconds))
        return {"caption": pair["caption"], "seed": pair["seed"], "base": base, "patch": patched}

    @mcp.tool()
    async def make_image(prompt: str, seed: int | None = None, patch: str | None = "fyre", strength: float = 1.0,
                         width: int = 1024, height: int = 1024, wait_seconds: float = 180) -> dict:
        """Make a character image. With the fyre patch, start the prompt with the trigger word 'fyr3'."""
        body = {"prompt": prompt, "seed": seed, "patch": patch, "strength": strength, "width": width, "height": height}
        job = await call("POST", "/v1/images", json={k: v for k, v in body.items() if v is not None or k == "patch"})
        return await finish(job, wait_seconds)

    @mcp.tool()
    async def job_status(job_id: str, wait_seconds: float = 0) -> dict:
        """Check a job (and optionally wait for it). Saves the output locally once done."""
        return await finish(await call("GET", f"/v1/jobs/{job_id}"), wait_seconds)

    @mcp.tool()
    async def cancel_job(job_id: str) -> dict:
        """Cancel a job that is still waiting in the queue."""
        job = await call("DELETE", f"/v1/jobs/{job_id}")
        return {"id": job["id"], "state": job["state"]}

    return mcp


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="patchbay MCP server")
    ap.add_argument("--http", action="store_true", help="serve over streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    server = build_server()
    if a.http:
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
