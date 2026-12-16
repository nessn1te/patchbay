import time

from fastapi.testclient import TestClient

from patchbay.api import create_app


def wait(c, job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/v1/jobs/{job_id}").json()
        if j["state"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_bed_from_level_uses_training_wording(settings):
    with TestClient(create_app(settings)) as c:
        job = c.post("/v1/beds", json={"level": 3, "scene": "rooftop", "duration": 5, "seed": 1}).json()
        assert job["caption"] == ("ness nite, Ness Nite style, Killing Chiron score, ambient score bed, loopable, instrumental, "
                                  "dark, melancholic, brooding, no drums, no percussion, warm low end, soft rolled-off highs, "
                                  "level 3 Tell Me, rooftop, 95 BPM, A minor")
        done = wait(c, job["id"])
        assert done["state"] == "done"
        r = c.get(done["output_url"])
        assert r.status_code == 200 and r.content[:4] == b"RIFF"


def test_same_seed_same_take_and_patch_changes_it(settings):
    with TestClient(create_app(settings)) as c:
        ids = [c.post("/v1/beds", json={"level": 2, "duration": 4, "seed": 9, "patch": p}).json()["id"]
               for p in ("chiron", "chiron", None)]
        a, b, base = (c.get(wait(c, i)["output_url"]).content for i in ids)
        assert a == b          # same seed, same patch -> same take
        assert a != base       # the patch changes the sound


def test_ab_pairs_share_seed(settings):
    with TestClient(create_app(settings)) as c:
        pair = c.post("/v1/beds/ab", json={"level": 5, "duration": 3}).json()
        assert pair["base"]["request"]["patch"] is None
        assert pair["base"]["request"]["seed"] == pair["seed"]


def test_validation_and_errors(settings):
    with TestClient(create_app(settings)) as c:
        assert c.post("/v1/beds", json={"duration": 5}).status_code == 422           # no level or prompt
        assert c.post("/v1/beds", json={"level": 9}).status_code == 422              # no level 9
        assert c.post("/v1/beds", json={"level": 1, "patch": "nope"}).status_code == 404
        assert c.get("/v1/jobs/missing").status_code == 404


def test_queue_full_and_cancel(settings):
    from dataclasses import replace

    s = replace(settings, max_queue=1)
    with TestClient(create_app(s)) as c:
        q = c.app.state.queue
        q._worker.cancel()  # freeze the worker so jobs stay queued
        first = c.post("/v1/beds", json={"level": 1, "duration": 2}).json()
        assert first["position"] == 1
        assert c.post("/v1/beds", json={"level": 1, "duration": 2}).status_code == 429
        assert c.delete(f"/v1/jobs/{first['id']}").json()["state"] == "cancelled"


def test_token_required_when_set(settings):
    from dataclasses import replace

    with TestClient(create_app(replace(settings, api_token="s3cret"))) as c:
        assert c.get("/v1/levels").status_code == 401
        assert c.get("/v1/levels", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/healthz").status_code == 200


def test_jobs_survive_restart(settings):
    with TestClient(create_app(settings)) as c:
        jid = c.post("/v1/beds", json={"level": 4, "duration": 2}).json()["id"]
        wait(c, jid)
    with TestClient(create_app(settings)) as c:
        assert c.get(f"/v1/jobs/{jid}").json()["state"] == "done"


def test_warmup_failure_shows_on_healthz(settings, monkeypatch):
    import time as _t

    from patchbay.backends.mock import MockBackend

    def boom(self):
        raise RuntimeError("no GPU")

    monkeypatch.setattr(MockBackend, "warmup", boom)
    with TestClient(create_app(settings)) as c:
        for _ in range(50):
            h = c.get("/healthz").json()
            if h["warm_error"]:
                break
            _t.sleep(0.02)
        assert h["ok"] is False and "no GPU" in h["warm_error"] and h["warm"] is False


def test_patch_path_finds_peft_adapter(tmp_path):
    from patchbay.backends.mock import MockBackend
    b = MockBackend(tmp_path)
    (tmp_path / "audio" / "run2" / "final" / "adapter").mkdir(parents=True)
    (tmp_path / "audio" / "run1b" / "final").mkdir(parents=True)
    assert b.patch_path("audio", "run2") == tmp_path / "audio" / "run2" / "final" / "adapter"
    assert b.patch_path("audio", "run1b") == tmp_path / "audio" / "run1b" / "final"


def test_web_ui_and_caption_preview(settings):
    with TestClient(create_app(settings)) as c:
        page = c.get("/")
        assert page.status_code == 200 and "<title>patchbay</title>" in page.text
        p = c.post("/v1/beds/preview", json={"level": 6, "scene": "snow"}).json()
        assert p["caption"].endswith("level 6 Serial, snow, 145 BPM") and p["bpm"] == 145
        assert c.get("/v1/jobs").json() == []  # a preview queues nothing


def test_bed_built_from_an_album_piece(settings, tmp_path):
    from dataclasses import replace

    src = tmp_path / "sources"
    src.mkdir()
    (src / "serial_music.wav").write_bytes(b"RIFF")
    s = replace(settings, source_dir=src)
    with TestClient(create_app(s)) as c:
        assert c.get("/v1/sources").json() == ["serial_music.wav"]
        body = {"level": 6, "scene": "snow", "duration": 4, "seed": 777, "source": "serial_music.wav"}
        ids = [c.post("/v1/beds", json={**body, **extra}).json()["id"]
               for extra in ({}, {}, {"cover_strength": 0.8}, {"source": None})]
        done = [wait(c, i) for i in ids]
        assert all(d["state"] == "done" for d in done)
        assert done[0]["meta"]["source"] == "serial_music.wav" and done[0]["meta"]["cover_strength"] == 0.5
        a, b, closer, words = (c.get(d["output_url"]).content for d in done)
        assert a == b and a != closer and a != words
        assert c.post("/v1/beds", json={**body, "source": "nope.wav"}).status_code == 404
        assert c.post("/v1/beds", json={**body, "source": "../secrets.wav"}).status_code == 422
        assert c.post("/v1/beds", json={**body, "cover_strength": 1.5}).status_code == 422


def test_preset_bank_and_your_own(settings):
    from patchbay import bank

    assert len(bank.FACTORY) >= 96 and len({p.name for p in bank.FACTORY}) == len(bank.FACTORY)
    assert {p.type for p in bank.FACTORY} == set(bank.TYPES)
    with TestClient(create_app(settings)) as c:
        b = c.get("/v1/presets").json()
        assert "Chase" in b["types"] and "drone" in b["tags"]
        snow = next(p for p in b["presets"] if p["name"] == "Snow Hush")
        # the preset adds its words after yours and fills in the knobs you didn't set
        prev = c.post("/v1/beds/preview", json={"level": 6, "scene": "snow", "prompt": "glass", "preset": snow["id"]}).json()
        assert prev["caption"].index("glass") < prev["caption"].index("slow, spacious")
        job = c.post("/v1/beds", json={"level": 6, "duration": 3, "seed": 1, "preset": "Snow Hush"}).json()
        assert wait(c, job["id"])["state"] == "done"
        assert c.post("/v1/beds", json={"level": 6, "preset": "nope"}).status_code == 404
        # save your own, use it alone (no level needed), then delete it
        mine = c.post("/v1/presets", json={"name": "Raft Drift", "type": "Calm", "tags": ["Water", " slow"],
                                           "words": "lapping water, slow drift", "strength": 0.6}).json()
        assert mine["bank"] == "Mine" and mine["tags"] == ["water", "slow"]
        assert c.get("/v1/presets").json()["presets"][0]["name"] == "Raft Drift"
        assert c.post("/v1/beds/preview", json={"preset": "mine:raft-drift"}).json()["caption"] == "lapping water, slow drift"
        assert c.delete("/v1/presets/factory:snow-hush").status_code == 404
        assert c.delete("/v1/presets/mine:raft-drift").status_code == 200
