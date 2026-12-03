"""Where each deck stem lives in the Live set, resolved by track name."""

from __future__ import annotations

from dataclasses import dataclass

DECKS = 8
STEMS: tuple[str, ...] = ("Vocals", "Drums", "Bass", "Other")
RESAMPLE_NAME = "Resample"


def track_name(deck: int, stem: int) -> str:
    """Name of the Live track for 0-based `deck` and `stem`, e.g. `D3 Bass`."""
    return f"D{deck + 1} {STEMS[stem]}"


def expected_names() -> list[str]:
    """Every track name the template must contain, stems first, then Resample."""
    return [track_name(d, s) for d in range(DECKS) for s in range(len(STEMS))] + [RESAMPLE_NAME]


class TemplateMissing(Exception):
    """The open set lacks template tracks; `.missing` lists their names."""

    def __init__(self, missing: list[str]):
        super().__init__(f"Template tracks missing: {', '.join(missing)}")
        self.missing = missing


@dataclass(frozen=True)
class Layout:
    """Track indices for the 32 stem tracks and the resample track."""

    stems: tuple[int, ...]  # 32 entries, deck-major
    resample: int

    def index(self, deck: int, stem: int) -> int:
        return self.stems[deck * len(STEMS) + stem]

    def deck_indices(self, deck: int) -> list[int]:
        base = deck * len(STEMS)
        return list(self.stems[base : base + len(STEMS)])

    def all_stem_indices(self) -> list[int]:
        return list(self.stems)


def resolve_layout(snapshot: dict) -> Layout:
    """Map the template's track names to indices in `get_session_snapshot` output.

    Only audio tracks count; a group or MIDI track with a template name is ignored.

    Raises:
        TemplateMissing: listing every expected name not found.
    """
    by_name: dict[str, int] = {}
    for track in snapshot.get("tracks", []):
        if track.get("type") != "audio":
            continue
        by_name.setdefault(track["name"], track["index"])
    missing = [n for n in expected_names() if n not in by_name]
    if missing:
        raise TemplateMissing(missing)
    stems = tuple(by_name[track_name(d, s)] for d in range(DECKS) for s in range(len(STEMS)))
    return Layout(stems=stems, resample=by_name[RESAMPLE_NAME])
