# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright"]
# ///
"""Take the README pictures from the running demo.

    cd backend && uv run python ../scripts/demo.py     # in one terminal
    uv run scripts/screenshots.py                      # in another

Writes to docs/images/: the desktop view, the iPad performance layout inside a drawn
tablet frame (landscape and portrait), and a short GIF of the grid being played. It drives
the Chrome that is already installed, so there is no browser to download, and it only ever
looks at the demo's invented tracks.
"""

from __future__ import annotations

import argparse
import base64
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"

FRAME = """<!doctype html><meta charset="utf-8">
<style>
  html, body {{ margin: 0; background: transparent; }}
  #pad {{ display: inline-block; margin: 24px; padding: 26px; border-radius: 46px;
         background: linear-gradient(145deg, #2c2d31, #121316);
         box-shadow: 0 0 0 2px #3c3d42, 0 28px 60px rgba(0, 0, 0, .45); position: relative; }}
  #pad::after {{ content: ""; position: absolute; {camera}; width: 8px; height: 8px; border-radius: 50%; background: #05060a; box-shadow: 0 0 0 2px #23242a; }}
  img {{ display: block; width: {w}px; height: {h}px; border-radius: 16px; }}
</style>
<div id="pad"><img src="data:image/png;base64,{data}"></div>"""


def settle(page: Page, url: str) -> None:
    page.goto(url)
    page.get_by_role("button", name="Deck 1 scene 1: Glass Harbor").wait_for()
    page.wait_for_timeout(1500)  # the first live frame and a few meter frames


def ipad(browser, url: str, w: int, h: int, name: str) -> None:
    """The touch layout at an iPad's size, then that picture inside a tablet frame."""
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=2, has_touch=True, is_mobile=True)
    page = ctx.new_page()
    settle(page, url)
    shot = page.screenshot(type="png")
    ctx.close()

    camera = "top: 9px; left: 50%" if h > w else "left: 9px; top: 50%"
    ctx = browser.new_context(viewport={"width": w + 140, "height": h + 140}, device_scale_factor=1)
    page = ctx.new_page()
    page.set_content(FRAME.format(w=w, h=h, camera=camera, data=base64.b64encode(shot).decode()))
    page.locator("#pad").screenshot(path=str(OUT / name), omit_background=True)
    ctx.close()


def desktop(browser, url: str) -> None:
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
    page = ctx.new_page()
    settle(page, url)
    page.get_by_role("button", name="Glass Harbor by Low Orbit").click()
    page.wait_for_timeout(600)
    page.screenshot(path=str(OUT / "fableton-desktop.jpg"), type="jpeg", quality=88)
    ctx.close()


def gif(browser, url: str) -> None:
    """Play the grid for a few seconds and keep the frames."""
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, device_scale_factor=1)
    page = ctx.new_page()
    settle(page, url)
    steps = [
        lambda: page.get_by_role("button", name="Night Bus North by Kestrel & Wren").click(),
        lambda: page.get_by_role("button", name="Deck 1 scene 2: Slow Weather").click(),
        lambda: page.get_by_role("button", name="Deck 2 Drums").click(),
        lambda: page.get_by_role("button", name="Deck 2 Bass").click(),
        lambda: page.get_by_role("button", name="Launch scene 3").click(),
        lambda: page.get_by_role("button", name="Deck 2 Drums").click(),
        lambda: page.get_by_role("button", name="Deck 2 Bass").click(),
        lambda: page.get_by_role("button", name="Launch scene 1").click(),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for step in [None, *steps]:
            if step:
                step()
            for _ in range(9):
                page.screenshot(path=f"{tmp}/f{n:04d}.png")
                n += 1
                page.wait_for_timeout(70)
        ctx.close()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "9", "-i", f"{tmp}/f%04d.png",
             "-vf", "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
             str(OUT / "fableton-grid.gif")],
            check=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--data", default=str(ROOT / "demo-data"))
    args = ap.parse_args()
    token = (Path(args.data) / "token").read_text().strip()
    url = f"http://localhost:{args.port}/?t={token}"
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        desktop(browser, url)
        ipad(browser, url, 1180, 820, "ipad-landscape.png")
        ipad(browser, url, 820, 1180, "ipad-portrait.png")
        gif(browser, url)
        browser.close()
    for f in ("fableton-desktop.jpg", "ipad-landscape.png", "ipad-portrait.png", "fableton-grid.gif"):
        print(f"{(OUT / f).stat().st_size / 1024:8.0f} KB  docs/images/{f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
