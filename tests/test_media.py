"""Build a song with a known form (A B A C A) from the mock synth and check the pipeline finds it."""
import json
import shutil

import numpy as np
import pytest

from patchbay.backends.mock import SR, render_bed, write_wav
from patchbay.media import render
from patchbay.media.cli import main
from patchbay.media.sections import kept_regions, lyric_sections, unique_lyric_blocks

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
BPM = 120
BAR = 2.0  # seconds at 120 BPM


def section(key, seed, bars=8, character=1.0):
    return render_bed(bars * BAR, BPM, key, seed, character)


@pytest.fixture
def song(tmp_path):
    A, B, C = section("A minor", 1), section("D major", 2, character=0.0), section("F# minor", 3, bars=6)
    audio = np.concatenate([A, B, A, C, A])
    d = tmp_path / "stems" / "TESTSONG"
    d.mkdir(parents=True)
    write_wav(d / "mix.wav", audio)
    (d / "song.json").write_text(json.dumps({"bpm": BPM}))
    (d / "lyrics.txt").write_text("[Chorus]\nla la\n[Verse]\nwords\n[Chorus]\nla la\n[Bridge]\nother\n")
    return d


def test_lyric_helpers():
    text = "[Chorus]\nla la\n[Verse]\nwords\n[Chorus]\nla la\n[Outro - guitar]\n"
    assert lyric_sections(text) == ["Chorus", "Verse", "Chorus", "Outro - guitar"]
    assert unique_lyric_blocks(text) == 2


def test_finds_repeats_and_trims(song, tmp_path):
    main(["analyze", str(song.parent)])
    plan = json.loads((song / "sections.json").read_text())
    segs = plan["segments"]
    assert segs[-1]["group"] == segs[0]["group"] and not segs[-1]["keep"]  # the last A is found as a repeat
    assert sum(not s["keep"] for s in segs) >= 2
    regions = kept_regions(plan)
    kept = sum(e - s for s, e in regions)
    assert 40 < kept < 52  # A + B + C = 16 + 16 + 12 s, the two repeats of A dropped

    out = tmp_path / "out"
    main(["prep", str(song.parent), str(out), "--lufs", "-16"])
    report = json.loads((out / "report.json").read_text())[0]
    assert abs(report["lufs_out"] + 16) < 1.0
    assert report["true_peak_out"] <= -0.9
    assert (out / "previews" / "testsong.mp3").stat().st_size > 10_000
    assert abs(render.probe_duration(out / "trimmed" / "testsong.wav") - report["trimmed_seconds"]) < 0.2


def test_hand_edited_plan_is_kept(song):
    main(["analyze", str(song.parent)])
    p = song / "sections.json"
    plan = json.loads(p.read_text())
    plan["source"] = "manual"
    plan["segments"][0]["keep"] = False
    p.write_text(json.dumps(plan))
    main(["analyze", str(song.parent)])
    assert json.loads(p.read_text())["segments"][0]["keep"] is False


def test_max_seconds_caps_length():
    plan = {"segments": [{"start": 0, "end": 30, "keep": True}, {"start": 30, "end": 60, "keep": False},
                         {"start": 60, "end": 120, "keep": True}]}
    assert kept_regions(plan) == [(0, 30), (60, 120)]
    assert kept_regions(plan, max_seconds=50) == [(0, 30), (60, 80)]


def test_loop_is_seamless(tmp_path):
    import numpy as np
    from patchbay.backends.mock import render_bed, write_wav
    from patchbay.media import render
    from patchbay.media.analyze import decode
    src, dst = tmp_path / "bed.wav", tmp_path / "loop" / "bed.wav"
    write_wav(src, render_bed(12.0, 90, "A minor", 7, 0.0))
    secs = render.make_loop(src, dst, xfade=2.0)
    assert abs(secs - 10.0) < 0.05
    y = decode(dst)
    # Wrapping end -> start should be no bigger a jump than a normal sample-to-sample step.
    step = np.abs(np.diff(y)).max()
    assert abs(y[0] - y[-1]) <= step * 1.5
