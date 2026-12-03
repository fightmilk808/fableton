from fableton.library.camelot import camelot_of, compatible, fold_bpm


def test_camelot_known_pairs():
    assert camelot_of(0, "major") == ("C major", "8B")
    assert camelot_of(9, "minor") == ("A minor", "8A")
    assert camelot_of(7, "major") == ("G major", "9B")
    assert camelot_of(5, "major") == ("F major", "7B")
    assert camelot_of(1, "minor") == ("C# minor", "12A")
    assert camelot_of(8, "minor") == ("G# minor", "1A")


def test_compatible_8A_is_8A_7A_9A_8B():
    assert compatible("8A") == ["8A", "7A", "9A", "8B"]


def test_compatible_wraps_12_to_1():
    assert compatible("12B") == ["12B", "11B", "1B", "12A"]
    assert compatible("1A") == ["1A", "12A", "2A", "1B"]


def test_compatible_none_is_empty():
    assert compatible(None) == []
    assert compatible("junk") == []


def test_fold_bpm_prefers_nearest_128():
    assert fold_bpm(62) == 124
    assert fold_bpm(250) == 125
    assert fold_bpm(128) == 128
    assert fold_bpm(90) == 90
