"""A short example set: 92 -> 110 -> 140 BPM over the demo library.

Track ids are the ones `scripts/demo.py` creates. For your own library, list ids and tempos
with `sqlite3 data/fableton.db "select id, title, bpm from tracks"` and swap them in.
"""

SALT_FLATS, NIGHT_BUS, GLASS_HARBOR, PAPER_LANTERNS = 4, 3, 1, 2
BPM = {SALT_FLATS: 92.0, NIGHT_BUS: 110.0, GLASS_HARBOR: 140.0, PAPER_LANTERNS: 140.0}
TEMPO0 = 92
RECORD = False          # True captures Live's output on the Resample track

BED, VOCAL = 0.80, 0.85  # Live's fader: 0.85 is 0 dB, about 37 dB per unit near the top

APPEARANCES = [
    # deck 1 opens with two 8-bar phrases; bass then drums drop out before the cut
    dict(name="Salt Flats", deck=0, track=SALT_FLATS, start=0, phrases=[0, 1], vol=BED, thin=True),
    # the next track's vocal is teased over the last window of the first
    dict(name="Night Bus North vocal (tease)", deck=4, track=NIGHT_BUS, start=1, phrases=[0], stems="V---", vol=VOCAL),
    dict(name="Night Bus North", deck=1, track=NIGHT_BUS, start=2, phrases=[0, 1, 2], vol=BED),
    # drums and bass only, under a vocal from another track
    dict(name="Glass Harbor (drums and bass)", deck=0, track=GLASS_HARBOR, start=5, phrases=[1, 2], stems="-DB-", vol=BED - 0.075),
    dict(name="Paper Lanterns vocal", deck=5, track=PAPER_LANTERNS, start=5, phrases=[(1, 16)], stems="V---", vol=VOCAL),
    dict(name="Glass Harbor", deck=1, track=GLASS_HARBOR, start=7, phrases=[2, 3], vol=BED),
]

# (window, beat, kind, value): tempo climbs while the drums are thin or out
EVENTS = [
    (1, 16, "tempo", 98), (1, 24, "tempo", 104), (2, 0, "tempo", 110),
    (4, 8, "tempo", 118), (4, 16, "tempo", 126), (4, 24, "tempo", 134), (5, 0, "tempo", 140),
]
