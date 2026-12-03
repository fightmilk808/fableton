from fableton.library.phrases import phrase_boundaries


def test_phrase_boundaries_every_8_bars():
    bpm = 120.0  # bar = 2 s
    rms = [1.0] * 40
    bounds = phrase_boundaries(first_downbeat_s=1.0, bpm=bpm, duration_s=81.0, bar_rms=rms)
    assert bounds == [1.0, 17.0, 33.0, 49.0, 65.0]


def test_phrase_boundary_added_at_6db_jump():
    bpm = 120.0
    rms = [0.1] * 12 + [0.5] * 20  # jump at bar 12 (x5 = +14 dB)
    bounds = phrase_boundaries(first_downbeat_s=0.0, bpm=bpm, duration_s=64.0, bar_rms=rms)
    assert 24.0 in bounds
    assert bounds == sorted(set(bounds))


def test_small_rise_does_not_add_boundary():
    bpm = 120.0
    rms = [0.5] * 4 + [0.8] * 12  # +4 dB only
    bounds = phrase_boundaries(first_downbeat_s=0.0, bpm=bpm, duration_s=32.0, bar_rms=rms)
    assert bounds == [0.0, 16.0]


def test_no_bpm_gives_single_boundary_at_zero():
    assert phrase_boundaries(first_downbeat_s=0.0, bpm=0.0, duration_s=30.0, bar_rms=[]) == [0.0]
