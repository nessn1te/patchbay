"""Demo: what a game build tool would do. Ask the API for one bed per level, plus an A/B, and save them.

Works against any patchbay API (mock on a laptop, GPU on Kaggle):
    PATCHBAY_API_URL=http://localhost:8000 python kaggle/demo_client.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx

API = os.environ.get("PATCHBAY_API_URL", "http://127.0.0.1:8000")
TAKES = Path(os.environ.get("PATCHBAY_TAKES", "./patchbay-takes"))
SECONDS = float(os.environ.get("PATCHBAY_DEMO_SECONDS", "30"))
TOKEN = os.environ.get("PATCHBAY_API_TOKEN")
PATCH = os.environ.get("PATCHBAY_DEMO_PATCH", "chiron")
PREFIX = os.environ.get("PATCHBAY_DEMO_PREFIX", "")
# Seeds that rendered cleanly on a T4 in the first run, so new takes line up with the old ones.
SEEDS = {2: 99, 7: 99}
AB_SEED = int(os.environ.get("PATCHBAY_DEMO_AB_SEED", "2024"))


def wait(c: httpx.Client, job: dict) -> dict:
    while job["state"] in ("queued", "running"):
        time.sleep(2)
        job = c.get(f"/v1/jobs/{job['id']}").json()
    return job


def save(c: httpx.Client, job: dict, name: str) -> None:
    if job["state"] != "done":
        print(f"  {name}: {job['state']} {job.get('error')}")
        return
    name = PREFIX + name
    (TAKES / f"{name}.wav").write_bytes(c.get(f"/v1/jobs/{job['id']}/output").content)
    print(f"  {name}.wav  {job.get('seconds_taken')}s  seed {job['meta'].get('seed_used', job['meta']['spec']['seed'])}")


def main() -> None:
    TAKES.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    with httpx.Client(base_url=API, headers=headers, timeout=60) as c:
        print("server:", c.get("/healthz").json()["backends"])
        levels = c.get("/v1/levels").json()
        # Queue everything first (the queue plays them one by one), then collect.
        jobs = {f"L{l['level']}-{l['scenes'][0].replace(' ', '-')}":
                c.post("/v1/beds", json={"level": l["level"], "scene": l["scenes"][0], "duration": SECONDS,
                                         "seed": SEEDS.get(l["level"], 1234), "patch": PATCH}).json()
                for l in levels}
        ab = c.post("/v1/beds/ab", json={"level": 3, "scene": "rooftop", "duration": SECONDS, "seed": AB_SEED,
                                        "patch": PATCH}).json()
        for name, job in jobs.items():
            save(c, wait(c, job), name)
        save(c, wait(c, ab["base"]), "AB-L3-rooftop-base")
        save(c, wait(c, ab["patch"]), "AB-L3-rooftop-patch")
        runs = [j for j in c.get("/v1/jobs").json()]
        (TAKES / "jobs.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
