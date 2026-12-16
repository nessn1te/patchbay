"""patchbay-store: check the bucket, upload a finished batch, find a take, and render it again.

    patchbay-store check                              # are the R2 settings right? (prints no secrets)
    patchbay-store upload beds/ --batch kaggle/batches/tune-2026-12-12.json
    patchbay-store ls L6-snow                         # find takes by any part of their key
    patchbay-store recipe <key>                       # print how a take was made
    patchbay-store again <key> --api http://127.0.0.1:8000   # queue the same request, same seed
    patchbay-store get <key> ./takes/                 # download a take

All of these read the PATCHBAY_R2_* variables described in patchbay/storage.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .storage import Store, patchbay_commit, slug

MEDIA = {".wav", ".flac", ".mp3", ".ogg", ".png", ".jpg", ".jpeg", ".webp", ".mp4"}


def _store() -> Store:
    store = Store.from_env()
    if store is None:
        sys.exit("Storage is off: set PATCHBAY_R2_BUCKET, PATCHBAY_R2_ACCOUNT_ID, "
                 "PATCHBAY_R2_ACCESS_KEY_ID and PATCHBAY_R2_SECRET_ACCESS_KEY.")
    return store


def cmd_check(_: argparse.Namespace) -> None:
    store = _store()
    print("bucket:", json.dumps(store.describe()))
    store.client.list_objects_v2(Bucket=store.bucket, Prefix=store.prefix + "/", MaxKeys=1)
    print("ok: credentials work and the bucket is reachable")


def _batch_entries(folder: Path, batch: Path | None) -> dict[str, dict]:
    """Per-take info from the batch file and from render_beds.py's beds.json report, by take name."""
    entries: dict[str, dict] = {}
    if batch:
        for e in json.loads(batch.read_text()):
            entries.setdefault(e["name"], {})["batch_entry"] = e
    report = folder / "beds.json"
    if report.exists():
        for e in json.loads(report.read_text()):
            entries.setdefault(e["name"], {})["report"] = e
    return entries


def cmd_upload(a: argparse.Namespace) -> None:
    """Upload a folder of finished files (e.g. render_beds.py's output) with a recipe JSON per file."""
    store, folder = _store(), Path(a.folder)
    batch = Path(a.batch) if a.batch else None
    label = slug(a.label or (batch.stem if batch else folder.resolve().name), 60)
    entries = _batch_entries(folder, batch)
    commit, now = patchbay_commit(), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    files = sorted(f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in MEDIA)
    if not files:
        sys.exit(f"No audio, image or video files under {folder}")
    for f in files:
        rel = f.relative_to(folder).as_posix()
        key = f"{store.prefix}/batches/{label}/{rel}"
        side = f.with_suffix(".json")
        recipe = json.loads(side.read_text()) if side.exists() and side.name != "beds.json" else {}
        recipe.update({"recipe_version": 1, "uploaded_at": now, "file": rel, "batch_label": label,
                       "batch_file": batch.name if batch else None, "patchbay_commit": recipe.get("patchbay_commit") or commit,
                       **entries.get(f.stem, {})})
        if a.dry_run:
            print("would upload", key)
            continue
        store.client.upload_file(str(f), store.bucket, key)
        store.client.put_object(Bucket=store.bucket, Key=key.rsplit(".", 1)[0] + ".json",
                                ContentType="application/json", Body=(json.dumps(recipe, indent=2) + "\n").encode())
        print("uploaded", key)
    if batch and not a.dry_run:
        store.client.upload_file(str(batch), store.bucket, f"{store.prefix}/batches/{label}/_batch/{batch.name}")
    print(f"{len(files)} files -> s3://{store.bucket}/{store.prefix}/batches/{label}/")


def cmd_ls(a: argparse.Namespace) -> None:
    for k in _store().list_recipes(a.text, a.limit):
        print(k)


def cmd_recipe(a: argparse.Namespace) -> None:
    print(json.dumps(_store().get_recipe(a.key), indent=2))


def cmd_again(a: argparse.Namespace) -> None:
    """Queue the recorded request again, pinned to the seed that was actually used."""
    import httpx

    r = _store().get_recipe(a.key)
    if not r.get("request"):
        sys.exit("This recipe has no API request recorded (uploaded from a folder), so it can't be re-queued.")
    body = dict(r["request"], seed=r.get("seed_used", r["request"].get("seed")))
    route = "/v1/beds" if r["kind"] == "audio" else "/v1/images"
    print("patch then:", json.dumps(r.get("patch")), " commit then:", r.get("patchbay_commit"))
    headers = {"Authorization": f"Bearer {a.token}"} if a.token else {}
    job = httpx.post(a.api.rstrip("/") + route, json=body, headers=headers, timeout=30).json()
    print(json.dumps(job, indent=2))


def cmd_get(a: argparse.Namespace) -> None:
    dest = Path(a.dest)
    if a.dest.endswith("/") or dest.is_dir():
        dest = dest / a.key.rsplit("/", 1)[-1]
    print(_store().download(a.key, dest))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="patchbay-store", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    up = sub.add_parser("upload")
    up.add_argument("folder")
    up.add_argument("--batch", help="the batch JSON the folder was rendered from")
    up.add_argument("--label", help="folder name in the bucket (default: batch file name)")
    up.add_argument("--dry-run", action="store_true")
    up.set_defaults(fn=cmd_upload)
    ls = sub.add_parser("ls")
    ls.add_argument("text", nargs="?", default="")
    ls.add_argument("--limit", type=int, default=200)
    ls.set_defaults(fn=cmd_ls)
    rc = sub.add_parser("recipe")
    rc.add_argument("key")
    rc.set_defaults(fn=cmd_recipe)
    ag = sub.add_parser("again")
    ag.add_argument("key")
    ag.add_argument("--api", default="http://127.0.0.1:8000")
    ag.add_argument("--token", default=None)
    ag.set_defaults(fn=cmd_again)
    gt = sub.add_parser("get")
    gt.add_argument("key")
    gt.add_argument("dest")
    gt.set_defaults(fn=cmd_get)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
