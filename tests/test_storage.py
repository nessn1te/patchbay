"""Cloud storage: off by default, and with a bucket every take lands next to a recipe that can re-render it."""
import json
import time

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from patchbay.api import create_app
from patchbay.storage import Store, object_key
from patchbay.store_cli import main as store_cli

R2_ENV = {"PATCHBAY_R2_BUCKET": "takes", "PATCHBAY_R2_ENDPOINT": "https://s3.amazonaws.com",
          "PATCHBAY_R2_ACCESS_KEY_ID": "test", "PATCHBAY_R2_SECRET_ACCESS_KEY": "test"}


def wait(c, job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/v1/jobs/{job_id}").json()
        if j["state"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


@pytest.fixture
def bucket(monkeypatch):
    for k, v in R2_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PATCHBAY_RUN_LABEL", "tune-2026-12-12.json")
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="takes")
        yield s3


def test_off_by_default_still_writes_local_recipe(settings, monkeypatch):
    for k in R2_ENV:
        monkeypatch.delenv(k, raising=False)
    assert Store.from_env() is None
    with TestClient(create_app(settings)) as c:
        job = wait(c, c.post("/v1/beds", json={"level": 6, "scene": "snow", "duration": 3, "seed": 777}).json()["id"])
    assert job["state"] == "done" and "storage" not in job["meta"]
    recipe = json.loads((settings.output_dir / "audio" / f"{job['id']}.json").read_text())
    assert recipe["seed_used"] == 777 and recipe["request"]["scene"] == "snow"


def test_half_configured_bucket_is_a_clear_error(monkeypatch):
    for k in R2_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PATCHBAY_R2_BUCKET", "takes")
    with pytest.raises(ValueError, match="PATCHBAY_R2_ACCESS_KEY_ID"):
        Store.from_env()


def test_take_and_recipe_uploaded(settings, bucket, tmp_path):
    patch = settings.patch_dir / "audio" / "run2" / "final" / "adapter"
    patch.mkdir(parents=True)
    (patch / "adapter_model.safetensors").write_bytes(b"weights v2")
    (settings.patch_dir / "audio" / "chiron").symlink_to(settings.patch_dir / "audio" / "run2")
    with TestClient(create_app(settings)) as c:
        body = {"level": 6, "scene": "snow", "duration": 3, "seed": 777, "patch": "chiron", "strength": 0.8}
        job = wait(c, c.post("/v1/beds", json=body).json()["id"])
    st = job["meta"]["storage"]
    assert st["key"].startswith("patchbay/audio/chiron-run2/") and st["key"].endswith(f"l6-snow_s777_str80_{job['id']}.wav")
    wav = bucket.get_object(Bucket="takes", Key=st["key"])["Body"].read()
    assert wav[:4] == b"RIFF"
    recipe = json.loads(bucket.get_object(Bucket="takes", Key=st["recipe_key"])["Body"].read())
    assert recipe["patch"]["name"] == "chiron" and recipe["patch"]["run"] == "run2" and len(recipe["patch"]["sha256"]) == 12
    assert recipe["strength"] == 0.8 and recipe["seed_used"] == 777 and recipe["run_label"] == "tune-2026-12-12.json"
    assert recipe["caption"].startswith("ness nite, Ness Nite style") and recipe["made_at"]
    assert "test" not in json.dumps(recipe)  # no credentials in the recipe


def test_upload_failure_keeps_the_take(settings, monkeypatch):
    for k, v in R2_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PATCHBAY_R2_ENDPOINT", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
    with TestClient(create_app(settings)) as c:
        job = wait(c, c.post("/v1/beds", json={"level": 1, "duration": 2, "seed": 1}).json()["id"])
        assert job["state"] == "done" and "error" in job["meta"]["storage"]
        assert c.get(job["output_url"]).status_code == 200


def test_key_without_level_uses_caption():
    r = {"kind": "image", "job_id": "abc", "seed_used": 5, "strength": 1.0, "made_at": "2026-12-15T22:00:00+00:00",
         "patch": None, "request": {"prompt": "Fyre on a rooftop"}, "caption": "Fyre on a rooftop"}
    assert object_key(r, "png") == "patchbay/image/base/2026-12-15/fyre-on-a-rooftop_s5_str100_abc.png"


def test_cli_uploads_a_batch_folder_and_finds_it(bucket, tmp_path, capsys):
    beds = tmp_path / "beds"
    (beds / "loops").mkdir(parents=True)
    (beds / "loops" / "L6-serial-snow-s777.wav").write_bytes(b"RIFFfake")
    (beds / "beds.json").write_text(json.dumps([{"name": "L6-serial-snow-s777", "seed_used": 777, "strength": 1.0}]))
    batch = tmp_path / "tune.json"
    batch.write_text(json.dumps([{"name": "L6-serial-snow-s777", "level": 6, "scene": "snow", "seed": 777}]))
    store_cli(["upload", str(beds), "--batch", str(batch)])
    key = "patchbay/batches/tune/loops/L6-serial-snow-s777"
    recipe = json.loads(bucket.get_object(Bucket="takes", Key=key + ".json")["Body"].read())
    assert recipe["report"]["seed_used"] == 777 and recipe["batch_entry"]["scene"] == "snow"
    assert bucket.get_object(Bucket="takes", Key="patchbay/batches/tune/_batch/tune.json")
    capsys.readouterr()
    store_cli(["ls", "snow"])
    assert key + ".json" in capsys.readouterr().out
