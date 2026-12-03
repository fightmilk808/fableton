"""Cover frame: the one fixed text layout every Daily Mix and Sunday Mix cover wears over its own drawing.

Covers drawn freely each day were hard to sort when the text moved around. So the drawing stays a new idea each day, and the text is always this frame:

  top-left      FABLETON · DAILY MIX   (or SUNDAY MIX)          top-right   No. 019
  bottom-left   STYLE NAME (condensed caps), optional italic tagline under it
  bottom-right  2026-11-09, and under it the length (and BPM when known)

Dark fades at the top and bottom keep the text readable on any art. The art fills the square (cover-fit), or with
fit="contain" sits whole between the bands. Draw the art WITHOUT any text, then run this.

usage: python cover_frame.py ART.png OUT.png --series daily|sunday|offline --no 19 --style Wildstyle
           --date 2026-11-09 --secs 743 [--tagline "the walls are sweating"] [--bpm "160 BPM"]
           [--crop l,t,r,b] [--fit cover|contain] [--jpeg OUT.jpg] [--label "GEMMA 4"]
--secs 0 with no --bpm leaves only the date bottom-right.
--crop takes fractions of the art (e.g. 0,.15,1,.93) and is only for reframing old covers that have text baked in.
--jpeg also writes the 1400 px JPEG to embed as APIC type 3.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent.parent / "references" / "fonts"
S = 1400
BG = (8, 7, 15)
INK = (236, 233, 245)
DIM = (150, 145, 175)
SERIES = {"daily": ("DAILY MIX", 3), "sunday": ("SUNDAY MIX", 2),
          "offline": ("OFFLINE", 3)}  # 2026-11-14: Fableton Offline = made with no paid models  # label, digits in the number


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)


def spaced(d: ImageDraw.ImageDraw, xy, text: str, f, fill, gap: int = 4, right: bool = False) -> None:
    w = sum(d.textlength(c, font=f) for c in text) + gap * (len(text) - 1)
    x, y = xy
    if right:
        x -= w
    for c in text:
        d.text((x, y), c, font=f, fill=fill, anchor="ls")
        x += d.textlength(c, font=f) + gap


def length(secs: float) -> str:
    secs = round(secs)
    return f"{secs // 60}:{secs % 60:02d}"


def frame(art: Image.Image, *, series: str, no: int, style: str, date: str, secs: float, tagline: str = "",
          bpm: str = "", label: str = "", top_left: str = "", top_right: str = "",
          bottom_right: str = "", bottom_right_size: int = 0, top_size: int = 27, crop: tuple[float, float, float, float] | None = None, fit: str = "cover") -> Image.Image:
    series_label, digits = SERIES[series]
    label = label or series_label
    art = art.convert("RGB")
    if crop:
        w, h = art.size
        art = art.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    img = Image.new("RGB", (S, S), BG)
    if fit == "contain":  # whole drawing between the text bands
        box = (S, 1000)
        r = min(box[0] / art.width, box[1] / art.height)
        art = art.resize((round(art.width * r), round(art.height * r)), Image.LANCZOS)
        img.paste(art, ((S - art.width) // 2, 150 + (box[1] - art.height) // 2))
    else:
        r = max(S / art.width, S / art.height)
        art = art.resize((round(art.width * r), round(art.height * r)), Image.LANCZOS)
        img.paste(art, ((S - art.width) // 2, (S - art.height) // 2))
    shade = Image.new("L", (S, S), 0)
    sd = ImageDraw.Draw(shade)
    for y in range(S):
        top = max(0.0, 1 - y / 190) * 235
        bot = max(0.0, (y - 1000) / 400) ** 1.4 * 245
        sd.line([(0, y), (S, y)], fill=int(min(255, max(top, bot))))
    img = Image.composite(Image.new("RGB", (S, S), BG), img, shade)
    d = ImageDraw.Draw(img)

    m, mono, monob = 90, font("GeistMono-Regular", 27), font("GeistMono-Bold", 27)
    tmono, tmonob, ty = font("GeistMono-Regular", top_size), font("GeistMono-Bold", top_size), 108 + round((top_size - 27) * 0.6)
    spaced(d, (m, ty), top_left or f"FABLETON  ·  {label}", tmono, INK, gap=round(5 * top_size / 27))
    spaced(d, (S - m, ty), top_right or f"No. {no:0{digits}d}", tmonob, INK, gap=round(4 * top_size / 27), right=True)

    size = 210
    while True:
        disp = font("BigShoulders-Bold", size)
        if d.textlength(style.upper(), font=disp) < 760 or size <= 120:
            break
        size -= 6
    d.text((m - 6, 1268 if tagline else 1300), style.upper(), font=disp, fill=INK, anchor="ls")
    if tagline:
        d.text((m, 1318), tagline, font=font("IBMPlexSerif-Italic", 34), fill=DIM, anchor="ls")
    line2 = "  ·  ".join(x for x in (length(secs) if secs > 0 else "", bpm) if x)  # --secs 0 and no --bpm: date only
    if bottom_right:  # one line of your own instead of the date and length
        line2 = ""
    if bottom_right and bottom_right_size:  # a big number in the display face, on the style name's baseline
        d.text((S - m + 4, 1300), bottom_right, font=font("BigShoulders-Bold", bottom_right_size), fill=INK, anchor="rs")
    else:
        spaced(d, (S - m, 1262 if line2 else 1300), bottom_right or date, monob, INK, right=True)
    if line2:
        spaced(d, (S - m, 1310), line2, mono, DIM, gap=3, right=True)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("art", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--series", choices=SERIES, required=True)
    p.add_argument("--no", type=int, required=True)
    p.add_argument("--style", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--secs", type=float, required=True)
    p.add_argument("--tagline", default="")
    p.add_argument("--bpm", default="")
    p.add_argument("--label", default="", help="replaces the series label after FABLETON, e.g. GEMMA 4")
    p.add_argument("--top-left", default="", help="replaces the whole top-left line")
    p.add_argument("--top-right", default="", help="replaces No. NNN")
    p.add_argument("--bottom-right", default="", help="replaces the date and length")
    p.add_argument("--top-size", type=int, default=27, help="size of the two top lines in px")
    p.add_argument("--bottom-right-size", type=int, default=0, help="draw --bottom-right big, in px (e.g. 150)")
    p.add_argument("--crop", default="")
    p.add_argument("--fit", choices=("cover", "contain"), default="cover")
    p.add_argument("--jpeg", type=Path)
    a = p.parse_args()
    crop = tuple(float(x) for x in a.crop.split(",")) if a.crop else None
    img = frame(Image.open(a.art), series=a.series, no=a.no, style=a.style, date=a.date, secs=a.secs,
                tagline=a.tagline, bpm=a.bpm, label=a.label, top_left=a.top_left, top_right=a.top_right, bottom_right=a.bottom_right, bottom_right_size=a.bottom_right_size, top_size=a.top_size, crop=crop, fit=a.fit)
    img.save(a.out)
    if a.jpeg:
        img.save(a.jpeg, quality=92)
    print(a.out)


if __name__ == "__main__":
    main()
