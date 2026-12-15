"""Optional cloud storage for finished takes: Cloudflare R2 (or any S3-compatible bucket).

Off by default. Set PATCHBAY_R2_BUCKET (plus the account id and an access key pair) and every finished
take is uploaded with a small JSON "recipe" next to it: which model, which patch and which version of
its weights, strength, the seed actually used, the caption, the workflow or batch file, the patchbay
commit and the time. Keys are built from that same information, so a take can be found by browsing the
bucket and re-rendered from its recipe.

    PATCHBAY_R2_ACCOUNT_ID         Cloudflare account id (builds https://<id>.r2.cloudflarestorage.com)
    PATCHBAY_R2_ENDPOINT           or a full S3 endpoint URL instead of the account id
    PATCHBAY_R2_BUCKET             bucket name; nothing is uploaded unless this is set
    PATCHBAY_R2_ACCESS_KEY_ID      R2 API token's access key id
    PATCHBAY_R2_SECRET_ACCESS_KEY  R2 API token's secret
    PATCHBAY_R2_PREFIX             top folder inside the bucket, default "patchbay"
    PATCHBAY_RUN_LABEL             optional free text saved in every recipe, e.g. the batch file name

Without these the render flow is exactly as before. The local recipe JSON is still written next to each
take in the outputs folder, because it costs nothing and makes local takes traceable too.
An upload failure never fails a render: the take stays on disk and the job records the error.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import mimetypes
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".ckpt")
RECIPE_VERSION = 1


# ---- recipe (metadata) ---------------------------------------------------------------------------
def slug(text: str | None, limit: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:limit].rstrip("-") or "none"


@lru_cache(maxsize=1)
def patchbay_commit() -> str | None:
    """The code version that made the take: PATCHBAY_COMMIT if set (Docker, Colab zips), else git."""
    if os.environ.get("PATCHBAY_COMMIT"):
        return os.environ["PATCHBAY_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=64)
def _hash_weights(folder: str, stamp: tuple) -> str | None:
    h = hashlib.sha256()
    found = False
    for f in sorted(Path(folder).rglob("*")):
        if f.is_file() and f.suffix in WEIGHT_SUFFIXES:
            found = True
            h.update(f.relative_to(folder).as_posix().encode())
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()[:12] if found else None


def patch_version(backend: Any, kind: str, patch: str | None) -> dict[str, Any] | None:
    """Which weights a patch name pointed at when the take was made.

    "chiron" is often a link to a training run folder (run1b, run2...), so the resolved folder name is the
    human version and a short sha256 of the weight files is the exact one. Hashes are cached per
    file size + mtime, so a 70 MB patch is read once per server, not once per take.
    """
    if not patch:
        return None
    try:
        p = backend.patch_path(kind, patch)
    except Exception:  # comfy patches live on the ComfyUI side, not in patch_dir
        return {"name": patch}
    real = Path(p).resolve()
    run = next((part for part in reversed(real.parts) if part not in ("final", "adapter")), real.name)
    files = sorted(f for f in real.rglob("*") if f.is_file() and f.suffix in WEIGHT_SUFFIXES)
    stamp = tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    return {"name": patch, "run": run, "sha256": _hash_weights(str(real), stamp) if files else None}


def build_recipe(job: Any, spec: Any, backend: Any) -> dict[str, Any]:
    """Everything needed to find a take again and render it again."""
    meta = dict(job.meta or {})
    spec_d = asdict(spec) if spec is not None else (meta.get("spec") or {})
    meta.pop("spec", None)
    meta.pop("storage", None)
    patch = spec_d.get("patch")
    finished = job.finished_at or dt.datetime.now(dt.timezone.utc).timestamp()
    return {
        "recipe_version": RECIPE_VERSION,
        "job_id": job.id,
        "kind": job.kind,
        "made_at": dt.datetime.fromtimestamp(finished, dt.timezone.utc).isoformat(timespec="seconds"),
        "backend": getattr(backend, "name", None),
        "model": meta.get("model") or getattr(backend, "model", None) or getattr(backend, "checkpoint", None),
        "patch": patch_version(backend, job.kind, patch),
        "strength": spec_d.get("strength"),
        "seed": spec_d.get("seed"),
        "seed_used": meta.get("seed_used", spec_d.get("seed")),
        "steps": spec_d.get("steps"),
        "caption": job.caption or spec_d.get("caption") or spec_d.get("prompt"),
        "workflow": meta.get("workflow"),
        "run_label": os.environ.get("PATCHBAY_RUN_LABEL") or None,
        "patchbay_commit": patchbay_commit(),
        "request": job.request,  # POST this back to /v1/beds or /v1/images to render it again
        "spec": spec_d,
        "backend_meta": meta,
    }


def object_key(recipe: dict[str, Any], ext: str, prefix: str = "patchbay") -> str:
    """<prefix>/<kind>/<patch>-<run>/<YYYY-MM-DD>/<caption-words>_s<seed>_str<strength>_<job>.<ext>

    Browsing the bucket goes kind -> which LoRA version -> which day -> which take, and the file name alone
    says the seed and strength, so two takes of the same bed sit side by side.
    """
    p = recipe.get("patch") or {}
    patch_part = slug(p.get("name") or "base", 24)
    if p.get("run") and slug(p["run"], 24) != patch_part:
        patch_part += "-" + slug(p["run"], 24)
    req = recipe.get("request") or {}
    words = " ".join(str(x) for x in (f"L{req['level']}" if req.get("level") else None, req.get("scene"))
                     if x) or recipe.get("caption") or recipe["kind"]
    strength = recipe.get("strength")
    name = f"{slug(words)}_s{recipe.get('seed_used')}"
    if strength is not None:
        name += f"_str{int(round(float(strength) * 100))}"
    name += f"_{recipe['job_id']}"
    day = (recipe.get("made_at") or "")[:10] or "undated"
    return f"{prefix.strip('/')}/{recipe['kind']}/{patch_part}/{day}/{name}.{ext.lstrip('.')}"


def write_local_recipe(take: Path, recipe: dict[str, Any]) -> Path:
    side = take.with_suffix(".json")
    side.write_text(json.dumps(recipe, indent=2) + "\n")
    return side


# ---- bucket --------------------------------------------------------------------------------------
@dataclass
class Store:
    bucket: str
    endpoint: str
    access_key: str
    secret_key: str
    prefix: str = "patchbay"

    @classmethod
    def from_env(cls) -> "Store | None":
        """Return a Store when PATCHBAY_R2_BUCKET is set, else None (storage off)."""
        bucket = os.environ.get("PATCHBAY_R2_BUCKET")
        if not bucket:
            return None
        endpoint = os.environ.get("PATCHBAY_R2_ENDPOINT")
        if not endpoint and os.environ.get("PATCHBAY_R2_ACCOUNT_ID"):
            endpoint = f"https://{os.environ['PATCHBAY_R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
        key = os.environ.get("PATCHBAY_R2_ACCESS_KEY_ID")
        secret = os.environ.get("PATCHBAY_R2_SECRET_ACCESS_KEY")
        missing = [n for n, v in (("PATCHBAY_R2_ACCOUNT_ID or PATCHBAY_R2_ENDPOINT", endpoint),
                                  ("PATCHBAY_R2_ACCESS_KEY_ID", key), ("PATCHBAY_R2_SECRET_ACCESS_KEY", secret)) if not v]
        if missing:
            raise ValueError("PATCHBAY_R2_BUCKET is set but these are missing: " + ", ".join(missing))
        return cls(bucket, endpoint, key, secret, os.environ.get("PATCHBAY_R2_PREFIX", "patchbay"))

    @property
    def client(self):
        if not hasattr(self, "_client"):
            try:
                import boto3
                from botocore.config import Config
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("Cloud storage needs boto3: pip install 'patchbay[storage]'") from e
            self._client = boto3.client(
                "s3", endpoint_url=self.endpoint, region_name="auto",
                aws_access_key_id=self.access_key, aws_secret_access_key=self.secret_key,
                config=Config(retries={"max_attempts": 5, "mode": "standard"}),
            )
        return self._client

    def describe(self) -> dict[str, Any]:  # never includes credentials
        return {"bucket": self.bucket, "endpoint": self.endpoint, "prefix": self.prefix}

    def put_take(self, take: Path, recipe: dict[str, Any]) -> dict[str, Any]:
        """Upload the take, then its recipe JSON under the same name. Returns the keys."""
        key = object_key(recipe, take.suffix, self.prefix)
        recipe_key = key.rsplit(".", 1)[0] + ".json"
        ctype = mimetypes.guess_type(take.name)[0] or "application/octet-stream"
        tags = {"job": str(recipe["job_id"]), "seed": str(recipe.get("seed_used")),
                "patch": str((recipe.get("patch") or {}).get("name") or "base")}
        self.client.upload_file(str(take), self.bucket, key,
                                ExtraArgs={"ContentType": ctype, "Metadata": tags})
        body = dict(recipe, storage={"bucket": self.bucket, "key": key})
        self.client.put_object(Bucket=self.bucket, Key=recipe_key, ContentType="application/json",
                               Body=(json.dumps(body, indent=2) + "\n").encode())
        return {"bucket": self.bucket, "key": key, "recipe_key": recipe_key}

    def list_recipes(self, contains: str = "", limit: int = 200) -> list[str]:
        keys: list[str] = []
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix + "/")
        for page in pages:
            for obj in page.get("Contents", []):
                k = obj["Key"]
                if k.endswith(".json") and contains.lower() in k.lower():
                    keys.append(k)
                    if len(keys) >= limit:
                        return keys
        return keys

    def get_recipe(self, key: str) -> dict[str, Any]:
        if not key.endswith(".json"):
            key = key.rsplit(".", 1)[0] + ".json"
        return json.loads(self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read())

    def download(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(dest))
        return dest
