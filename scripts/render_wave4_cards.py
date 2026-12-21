#!/usr/bin/env python3
"""Render Bonelli Systems 4K Retina Cards (1280x720 logical @ device_scale_factor=3 -> 3840x2160 PNG)."""
from __future__ import annotations

import pathlib
import sys
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_HTMLS = [
    ROOT / "assets" / "hyperion-m5u-wave4-retina-4k.html",
    ROOT / "assets" / "hyperion-m5u-wave3-vs-wave4-comparison-4k.html",
]


def render_card(html_path: pathlib.Path, png_path: pathlib.Path) -> None:
    url = html_path.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=3)
        page.goto(url, wait_until="networkidle", timeout=60000)
        page.evaluate("() => document.fonts.ready")
        page.wait_for_timeout(500)
        page.screenshot(path=str(png_path), full_page=False)
        browser.close()
    print(f"Rendered {png_path} ({png_path.stat().st_size:,} bytes)")


def main() -> None:
    targets = [pathlib.Path(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else DEFAULT_HTMLS
    for html in targets:
        png = html.with_suffix(".png")
        render_card(html, png)


if __name__ == "__main__":
    main()
