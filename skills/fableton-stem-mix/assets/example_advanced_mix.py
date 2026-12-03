"""Advanced example: multi-deck stem layering with teases, thin-outs, and mid-phrase events.

Replace track IDs and BPM values with real ones from your library.
"""

TRACK_A, TRACK_B, TRACK_C = 12, 27, 41
BPM = {TRACK_A: 124.0, TRACK_B: 128.0, TRACK_C: 126.0}
TEMPO0 = 124
RECORD = False

BED, VOCAL, UNDER = 0.80, 0.86, 0.72

APPEARANCES = [
    # Open with A full
    dict(name="A open", deck=0, track=TRACK_A, start=0, phrases=[0, 1], vol=BED, thin=True),

    # Tease B vocal over the thin-out
    dict(name="B tease", deck=4, track=TRACK_B, start=1, phrases=[0], stems="V---", vol=VOCAL),

    # B full lands; A drums stay under for one window as a layer
    dict(name="B main", deck=1, track=TRACK_B, start=2, phrases=[0, 1, 2], vol=BED),
    dict(name="A drums under", deck=0, track=TRACK_A, start=2, phrases=[2], stems="-D--", vol=UNDER),

    # C other + B drums for a melodic breakdown, then C full
    dict(name="C other", deck=2, track=TRACK_C, start=5, phrases=[1], stems="---O", vol=0.75),
    dict(name="B drums keep", deck=1, track=TRACK_B, start=5, phrases=[3], stems="-D--", vol=0.78),
    dict(name="C full", deck=2, track=TRACK_C, start=6, phrases=[2, 3], vol=BED,
         events=[(0, 12, "stems", "VD-O"), (0, 20, "stems", "VDBO")]),

    # Return of A vocal as closer
    dict(name="A vocal closer", deck=5, track=TRACK_A, start=8, phrases=[(3, 16)], stems="V---", vol=VOCAL),
]

EVENTS = [
    (1, 20, "tempo", 126),
    (2, 0, "tempo", 128),
    (5, 8, "tempo", 126),
]
