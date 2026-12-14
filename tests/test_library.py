import json
import shutil

import pytest
from fastapi.testclient import TestClient

from patchbay.api import create_app
from patchbay.config import Settings
from patchbay.library import Library
from patchbay.library.build import bed_key
from patchbay.library.godot import read_map

# A trimmed Audio Zones map, as Godot saves it: a box zone under a rotated parent, and a sphere landmark.
TSCN = """[gd_scene load_steps=5 format=3]

[ext_resource type="Script" path="res://addons/audio_zones/audio_zone.gd" id="1_zone"]
[ext_resource type="AudioStream" path="res://assets/full_game/audio/beds/lake_scene_bed.ogg" id="2_bed"]
[ext_resource type="AudioStream" path="res://assets/full_game/audio/beds/alt/lake_alt.ogg" id="3_alt"]

[sub_resource type="Resource" id="L1"]
id = &"lake_bed"
stream = ExtResource("2_bed")

[sub_resource type="Resource" id="L2"]
id = &"lake_alt"
stream = ExtResource("3_alt")

[node name="LakeAudio" type="Node3D"]

[node name="Turned" type="Node3D" parent="."]
transform = Transform3D(0, 0, -1, 0, 1, 0, 1, 0, 0, 10, 0, 20)

[node name="Lake" type="Area3D" parent="Turned"]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 2, 0, 0)
script = ExtResource("1_zone")
size = Vector3(40, 6, 30)
fade = 0.0
layers = [SubResource("L1")]

[node name="NearTheRaft" type="Area3D" parent="."]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, -3.5, 0, 4)
script = ExtResource("1_zone")
shape = 1
radius = 6.0
priority = 1
places = [&"lake", &"raft"]
layers = [SubResource("L2")]
"""


def test_read_map_parses_zones_beds_and_transforms(tmp_path):
    p = tmp_path / "l2_lake_audio.tscn"
    p.write_text(TSCN)
    m = read_map(p)
    assert m["id"] == "l2_lake_audio" and m["root"] == "LakeAudio"
    lake, raft = m["zones"]
    # Parent turned 90 degrees and moved to (10, 20); the child's local (2, 0) lands at (10, 22).
    assert (lake["shape"], lake["x"], lake["z"]) == ("box", 10.0, 22.0)
    assert abs(abs(lake["yaw_deg"]) - 90) < 1e-6
    assert (lake["w"], lake["d"], lake["fade"]) == (40.0, 30.0, 0.0)
    assert lake["beds"] == [{"layer": "lake_bed", "stream": "res://assets/full_game/audio/beds/lake_scene_bed.ogg"}]
    assert (raft["shape"], raft["r"], raft["x"], raft["z"], raft["priority"]) == ("sphere", 6.0, -3.5, 4.0, 1)
    assert raft["places"] == ["lake", "raft"] and raft["fade"] == 4.0


def test_bed_key_matches_config_and_godot_paths():
    assert bed_key("res://assets/full_game/audio/beds/alt/lake_alt.ogg") == "alt/lake_alt.ogg"
    assert bed_key("beds/alt/lake_alt.ogg") == "alt/lake_alt.ogg"
    assert bed_key("beds/lake_scene_bed.ogg") == bed_key("res://x/beds/lake_scene_bed.ogg") == "lake_scene_bed.ogg"


def test_library_files_stay_inside_and_media_only(tmp_path):
    root = tmp_path / "lib"
    (root / "audio").mkdir(parents=True)
    (root / "audio" / "a.mp3").write_bytes(b"ID3")
    (root / "notes.txt").write_text("x")
    (tmp_path / "secret.mp3").write_bytes(b"ID3")
    lib = Library(root)
    assert lib.file("audio/a.mp3") is not None
    assert lib.file("../secret.mp3") is None
    assert lib.file("notes.txt") is None
    assert lib.file("audio/missing.mp3") is None


def test_library_endpoint_404_until_set(settings):
    with TestClient(create_app(settings)) as c:
        r = c.get("/v1/library")
        assert r.status_code == 404 and "patchbay-library" in r.json()["detail"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_demo_library_is_served(tmp_path):
    from patchbay.library.build import demo

    out = tmp_path / "lib"
    demo(out)
    lib = json.loads((out / "library.json").read_text())
    assert lib["scenes"] and lib["maps"]
    scene = lib["scenes"][0]
    take = scene["takes"][0]
    assert len(take["peaks"]) == 240 and take["seconds"] > 0
    s = Settings(backend="mock", output_dir=tmp_path / "o", patch_dir=tmp_path / "p", library_dir=out)
    with TestClient(create_app(s)) as c:
        assert c.get("/v1/library").json()["title"] == lib["title"]
        r = c.get(f"/v1/library/files/{take['file']}")
        assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"
        assert c.get("/v1/library/files/..%2Flibrary.json").status_code == 404


def test_pick_is_saved_beside_the_library_and_survives_rebuilds(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    lib_json = {"title": "T", "maps": [], "scenes": [
        {"id": "l2-church", "pick": "s404", "takes": [{"id": "s101"}, {"id": "s404"}]}]}
    (root / "library.json").write_text(json.dumps(lib_json))
    s = Settings(backend="mock", output_dir=tmp_path / "o", patch_dir=tmp_path / "p", library_dir=root)
    with TestClient(create_app(s)) as c:
        sc = c.get("/v1/library").json()["scenes"][0]
        assert (sc["pick"], sc["game"]) == ("s404", "s404")
        assert c.put("/v1/library/scenes/l2-church/pick", json={"take": "s101"}).json() == {"scene": "l2-church", "pick": "s101"}
        assert c.put("/v1/library/scenes/l2-church/pick", json={"take": "s999"}).status_code == 404
        assert c.put("/v1/library/scenes/nope/pick", json={"take": "s101"}).status_code == 404
        sc = c.get("/v1/library").json()["scenes"][0]
        assert (sc["pick"], sc["game"]) == ("s101", "s404")
    # A rebuild rewrites library.json; the pick lives in picks.json and still applies.
    (root / "library.json").write_text(json.dumps(lib_json))
    assert Library(root).load()["scenes"][0]["pick"] == "s101"


def test_send_to_game_writes_ogg_and_backs_up_the_old_bed(tmp_path):
    sf = pytest.importorskip("soundfile")
    import numpy as np

    game = tmp_path / "game" / "beds"
    game.mkdir(parents=True)
    (game / "church_scene_bed.ogg").write_bytes(b"old bed")
    src = tmp_path / "takes" / "church-s101.wav"
    src.parent.mkdir()
    sf.write(str(src), np.zeros((8000, 2)), 8000)
    root = tmp_path / "lib"
    root.mkdir()
    (root / "library.json").write_text(json.dumps({"title": "T", "maps": [], "game_backups": str(tmp_path / "backups"),
        "scenes": [{"id": "l2-church", "pick": "s404", "game_file": str(game / "church_scene_bed.ogg"),
                    "takes": [{"id": "s101", "source": str(src)}, {"id": "s404", "source": str(tmp_path / "missing.flac")}]}]}))
    s = Settings(backend="mock", output_dir=tmp_path / "o", patch_dir=tmp_path / "p", library_dir=root)
    with TestClient(create_app(s)) as c:
        assert c.get("/v1/library").json()["scenes"][0]["game"] == "s404"
        r = c.post("/v1/library/scenes/l2-church/send-to-game", json={"take": "s101"}).json()
        assert r["take"] == "s101" and r["seconds"] == 1.0
        assert open(r["backup"], "rb").read() == b"old bed"
        info = sf.info(str(game / "church_scene_bed.ogg"))
        assert (info.format, info.subtype) == ("OGG", "VORBIS")
        assert c.get("/v1/library").json()["scenes"][0]["game"] == "s101"
        assert c.post("/v1/library/scenes/l2-church/send-to-game", json={"take": "s404"}).status_code == 409
        assert c.post("/v1/library/scenes/l2-church/send-to-game", json={"take": "nope"}).status_code == 404
    assert [p.name for p in game.iterdir()] == ["church_scene_bed.ogg"]
