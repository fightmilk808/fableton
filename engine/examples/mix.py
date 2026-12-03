"""Example plan: Act III -> IV of a daily mix (86 -> 93 BPM), instrumental beds, own-record hooks."""
# Track ids are from one library; swap in yours (see the README). Bars and times are those records' own.
from fableton_engine.plan import hook, pattern, fills_every, SOUND

REPO = "~/fableton"   # your Fableton checkout; FABLETON_REPO overrides it
TITLE = "Example Mix"
TAGS = {"album": "Mixes", "date": "2026-12-03"}
Z3, Z4 = 86.0, 93.0
BEDS = {
    "mobb": dict(track=804, a=9, b=33, bpm=Z3, nominal=87.0, source="instrumental"),
    "twof": dict(track=735, a=17, b=41, bpm=Z3, nominal=86.0, source="instrumental"),
    "oski": dict(track=548, a=17, b=41, bpm=Z3, nominal=85.0, source="instrumental"),
    "savoy": dict(track=615, a=21, b=45, bpm=Z4, nominal=92.0, source="instrumental"),
}
TRACKS = {"kool": 288}
TRACKS_NOMINAL = {"kool": 102.4}
CUE = [
    dict(t="mobb", a=9, b=33, intro_fade=True),
    dict(t="twof", a=17, b=41, join=("seamless", None)),
    dict(t="oski", a=17, b=41, join=("seamless", None)),
    dict(t="savoy", a=21, b=45, join=("seamless", None), outro=True),
]
HOOKS = {
    "mobb_click": ("mobb", 216.60, 220.50, None, 0.20, "Mobb Deep: click, clack"),
    "mobb_verse": ("mobb", 22.29, 44.80, 22.29, 0.30, "Mobb Deep: first verse, rides clean over its own bed"),
    "kool_throat": ("kool", 40.75, 42.55, None, 0.15, "DJ Kool: let me clear my throat"),
    "oski_hot": ("oski", 43.35, 45.30, None, 0.15, "Oski: own hook"),
    "savoy_busy": ("savoy", 48.80, 52.30, None, 0.25, "Savoy: own hook"),
    "savoy_bow": ("savoy", 70.40, 72.20, None, 0.15, "Savoy: bow wow"),
}
MOB = 87.0
CHOPS = [
    ("mobb", 9, 1, "phrase", "mobb_click", hook(SOUND, fin=0.01)),
    ("mobb", 13, 1, "phrase", "mobb_verse", hook(-2.5, src_bpm=MOB, fin=0.02, fout=0.3)),
    ("mobb", 29, 1, "phrase", "kool_throat", hook(-8.0, fin=0.01)),
    ("twof", 17, 1, "phrase", "oski_hot", hook(-9.0, fin=0.01)),
    ("twof", 33, 1, "phrase", "kool_throat", hook(-8.0, fin=0.01)),
    ("oski", 17, 1, "phrase", "oski_hot", hook(SOUND, fin=0.01)),
    ("savoy", 21, 1, "phrase", "savoy_busy", hook(SOUND, fin=0.02)),
    ("savoy", 29, 1, "phrase", "savoy_bow", hook(-8.0, fin=0.01)),
]
PATTERNS = [
    pattern("mobb", 27, 30, "mobb_click", "o", "p", [0, 1, 2, 3, 4], 12, 0.54, "stutter"),
    pattern("twof", 19, 23, "savoy_bow", "u", "t", [0, 1, 2, 3, 4], 13, 0.54, "stutter"),
    pattern("twof", 35, 39, "mobb_click", "l", "m", [0, 2, 4], 12, 0.5, None),
    pattern("oski", 19, 23, "oski_hot", "v", "c", [0, 1, 2, 3], 12, 0.54, "push"),
    pattern("oski", 27, 31, "kool_throat", "g", "j", [0, 1, 2], 13, 0.5, "stutter"),
    pattern("savoy", 23, 27, "savoy_bow", "a", "b", [0, 1, 2, 3, 4, 5], 12, 0.54, "stutter"),
    pattern("savoy", 31, 35, "mobb_click", "q", "p", [0, 2, 4], 13, 0.5, "push"),
]
HOLDS = {
    "twof": [(34, 2, 30, 2, 1), (34, 4, 30, 4, 1), (38, 4, 36, 4, 1)],
    "oski": [(24, 4, 22, 4, 1), (33, 4, 31, 4, 1), (35, 4, 31, 4, 1), (37, 4, 31, 4, 1), (39, 4, 31, 4, 1), (40, 4, 30, 4, 1)],
    "savoy": [(28, 2, 26, 2, 1), (36, 2, 34, 2, 3)],
}
FILLS = {n: fills_every(BEDS[n]["a"], BEDS[n]["b"]) for n in BEDS}
BED_LEAD = {"mobb": 0.0015, "twof": 0.0116, "oski": -0.0022, "savoy": 0.008}
NOTES = {
    "mobb": "instrumental, 86 BPM; its first verse rides clean, \"click, clack\" chopped",
    "twof": "instrumental; Savoy's \"bow wow\" and Mobb Deep's \"click\" as parts",
    "oski": "instrumental; its own hook, DJ Kool chopped; glide 86 -> 93",
    "savoy": "instrumental, 93 BPM; its own hooks; closes at 93",
}
