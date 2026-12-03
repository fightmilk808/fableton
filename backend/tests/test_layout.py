import pytest

from fableton.live.layout import RESAMPLE_NAME, STEMS, Layout, TemplateMissing, resolve_layout, track_name


def snapshot_with(names: list[str], types: list[str] | None = None) -> dict:
    types = types or ["audio"] * len(names)
    return {"tracks": [{"index": i, "name": n, "type": t} for i, (n, t) in enumerate(zip(names, types))]}


def full_names() -> list[str]:
    return [track_name(d, s) for d in range(8) for s in range(4)] + [RESAMPLE_NAME]


def test_track_name_format():
    assert track_name(0, 0) == "D1 Vocals"
    assert track_name(2, 2) == "D3 Bass"
    assert track_name(7, 3) == "D8 Other"
    assert STEMS == ("Vocals", "Drums", "Bass", "Other")


def test_resolve_layout_maps_names_to_indices_despite_group_tracks():
    names = ["Intro MIDI"]
    types = ["midi"]
    for d in range(8):
        names.append(f"Deck {d + 1}")
        types.append("group")
        for s in range(4):
            names.append(track_name(d, s))
            types.append("audio")
    names.append(RESAMPLE_NAME)
    types.append("audio")
    layout = resolve_layout(snapshot_with(names, types))
    assert isinstance(layout, Layout)
    assert layout.index(0, 0) == 2
    assert layout.index(0, 3) == 5
    assert layout.index(1, 0) == 7
    assert layout.deck_indices(1) == [7, 8, 9, 10]
    assert layout.resample == len(names) - 1


def test_resolve_layout_reports_every_missing_name():
    names = full_names()
    names.remove("D4 Bass")
    names.remove(RESAMPLE_NAME)
    with pytest.raises(TemplateMissing) as exc:
        resolve_layout(snapshot_with(names))
    assert exc.value.missing == ["D4 Bass", RESAMPLE_NAME]


def test_resolve_layout_ignores_a_group_named_like_a_stem_track():
    names = full_names()
    names.insert(0, "D1 Vocals")
    types = ["group"] + ["audio"] * (len(names) - 1)
    layout = resolve_layout(snapshot_with(names, types))
    assert layout.index(0, 0) == 1


def test_all_indices_cover_32_tracks_plus_resample():
    layout = resolve_layout(snapshot_with(full_names()))
    assert layout.all_stem_indices() == list(range(32))
    assert layout.resample == 32
