from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from fableton_engine import dsp, grid, measure, prep, render
from fableton_engine.project import Mix

from .conftest import RECORDS, write_beats

SR = dsp.SR
needs_rubberband = pytest.mark.skipif(not shutil.which("rubberband"), reason="rubberband is not installed")

PLAN = '''
from fableton_engine.plan import hook, pattern, fills_every
REPO = {repo!r}
TITLE = "Test Mix"
BEDS = {{
    "alpha": dict(track=1, a=1, b=17, bpm=120.0, source="instrumental"),
    "bravo": dict(track=2, a=1, b=17, bpm=120.0, source="instrumental"),
    "charlie": dict(track=3, a=1, b=17, bpm=126.0),
}}
CUE = [
    dict(t="alpha", a=1, b=17, intro_fade=True),
    dict(t="bravo", a=1, b=17, join=("seamless", None)),
    dict(t="charlie", a=1, b=17, join=("seamless", None), outro=True),
]
HOOKS = {{"tone": ("alpha", {tone_start}, {tone_end}, None, 0.1, "a sung tone")}}
CHOPS = [("bravo", 5, 1, "phrase", "tone", hook(-6.0))]
PATTERNS = [pattern("charlie", 5, 8, "tone", "a", "b", [0], 13, 0.54, "stutter")]
PICK = {{"tone": [[0.0, 0.25]]}}
HOLDS = {{"bravo": [(9, 3, 8, 3, 1)]}}
FILLS = {{"alpha": fills_every(1, 17)}}
NAMES = {{"alpha": "Test - Alpha", "bravo": "Test - Bravo", "charlie": "Test - Charlie"}}
'''


@pytest.fixture(scope="module")
def mix(library, tmp_path_factory) -> Mix:
    d = tmp_path_factory.mktemp("mix")
    _, bpm, first, _, _ = RECORDS["alpha"]
    tone = first + 3 * 4 * 60 / bpm  # bar 4, where the synthetic vocal sings
    (d / "mix.py").write_text(PLAN.format(repo=str(library), tone_start=round(tone, 3), tone_end=round(tone + 1.0, 3)))
    write_beats(d)
    return Mix(d)


def test_fit_recovers_tempo_and_phase():
    beat = 60 / 128
    b = [0.31 + k * beat + (0.004 if k % 3 else -0.003) for k in range(200)]
    tempo, P, first, err, agree = grid.fit(b, b[2::4], 128)
    assert abs(tempo - 128) < 0.05
    assert abs(first - (0.31 + 2 * beat)) < 0.01
    assert err < 6 and agree == 1.0


def test_scan_prefers_the_real_tempo_over_half_time():
    beat = 60 / 140
    b = [0.2 + k * beat for k in range(300)]
    best = grid.scan(b, b[::4])[0]
    assert abs(best["bpm"] - 140) < 0.2


def test_limiter_holds_the_ceiling():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((SR * 3, 2)) * 0.6).astype(np.float32)
    assert dsp.true_peak_db(dsp.limiter(x, ceiling_db=-1.3)) < -1.0


def test_sources_and_grids(mix):
    prep.sources(mix, log=lambda *_: None)
    G = prep.grids(mix, log=lambda *_: None)
    for name, (_, bpm, first, _, _) in RECORDS.items():
        assert abs(G[name]["bpm"] - bpm) < 0.05
        assert abs(G[name]["first_downbeat"] - first) < 0.005
    alpha = dsp.load(mix.src("alpha"))
    vocals = mix.lib.stem(1, "vocals")
    # an instrumental source carries no vocal: its correlation with the vocal stem is ~0
    assert abs(float(np.dot(alpha[:, 0], vocals[: len(alpha), 0]))) < 1e-3 * float(np.dot(vocals[:, 0], vocals[:, 0]))
    sec = grid.sections(G["alpha"])
    assert sec["vocal_runs"] == [] or all(b >= a for a, b in sec["vocal_runs"])


@needs_rubberband
def test_beds_hooks_render_measure_finish(mix, tmp_path):
    quiet = lambda *_: None  # noqa: E731
    prep.sources(mix, log=quiet)
    prep.grids(mix, log=quiet)
    GP = prep.beds(mix, log=quiet)
    assert GP["charlie"]["bpm"] == 126.0 and abs(GP["charlie"]["ratio"] - 1.0) < 1e-3
    fxm = prep.hooks(mix, log=quiet)
    assert 0.9 < fxm["tone"]["len"] < 1.1
    prep.slices(mix, log=quiet)

    path = render.run(mix, "1", log=quiet)
    out = dsp.load(path)
    segs = json.load(open(mix.render_base("1") + "-segs.json"))
    starts = [s["start"] for s in segs["segs"]]
    # three 16-bar beds back to back: 120, 120, then a glide to 126 at the end of bravo
    bar120, bar126 = 4 * 60 / 120, 4 * 60 / 126
    assert abs((starts[1] - starts[0]) - 16 * bar120) < 0.1
    assert 16 * bar126 < starts[2] - starts[1] < 16 * bar120
    assert segs["hits"], "the pattern placed no hits"
    assert dsp.true_peak_db(out) <= -1.0
    report = open(mix.render_base("1") + "-report.txt").read()
    assert "seamless" in report and "pattern" in report and "phrase" in report

    m = measure.render(mix, "1", fade=8.0, log=quiet)
    assert -14.5 < m["lufs"] < -9.0
    assert m["holes"] == []
    assert m["vocals"], "the borrowed vocal did not reach the vox bus"

    pytest.importorskip("mutagen")
    from mutagen.id3 import ID3

    from fableton_engine import tag

    mp3 = tmp_path / "test.mp3"
    tag.finish(mix, "1", str(mp3), log=quiet)
    tags = ID3(mp3)
    assert str(tags["TIT2"]) == "Test Mix"
    lyrics = tags.getall("USLT")[0].text
    assert "Test - Alpha" in lyrics and "Test - Charlie" in lyrics
    assert len(tags.getall("CHAP")) == 3
    assert Path(mix.p("tracklist.txt")).read_text().startswith("Test Mix\n0:00  Test - Alpha")


def test_holes_flags_a_native_stop(mix):
    if not Path(mix.p("prep", "bravo.wav")).exists():
        pytest.skip("beds not prepared (needs rubberband)")
    g = mix.load("prep/grids.json")["bravo"]
    x = dsp.load(mix.p("prep", "bravo.wav"))
    i = int((g["first_downbeat"] + (4 * 4 + 1) * g["beat"]) * SR)  # bar 5, beat 2
    x[i:i + int(g["beat"] * SR)] = 0
    dsp.save_wav(mix.p("prep", "bravo.wav"), x)
    bad = measure.holes(mix, "bravo", 1, 9, log=lambda *_: None)
    assert (5, 2) in [(b, bt) for b, bt, *_ in bad]
