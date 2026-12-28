"""Exercise the actual offline HTML from a local path, even without networking."""

import argparse
import json
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(file, shot=None, single=False):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM") or None)
        page = browser.new_page(viewport={"width": 1360, "height": 975}, accept_downloads=True)
        errors = []
        network = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: network.append(r.url) if r.url.startswith("http") else None)
        page.goto(Path(file).resolve().as_uri())
        el = page.locator
        expect(el(".class")).to_have_count(6)
        page.evaluate("document.fonts.ready")
        page.wait_for_function("document.querySelector('canvas').width>320")
        if shot:
            page.screenshot(path=str(shot), full_page=True)
        if single:
            expect(el("#ply")).to_be_hidden()
            expect(el("[data-mode=scene]")).to_be_hidden()
        else:
            expect(el("h1")).to_have_text("Raummodell")
            before = el("#canvas").screenshot()
            box = el("#canvas").bounding_box()
            page.mouse.move(box["x"] + 120, box["y"] + 120)
            page.mouse.down()
            page.mouse.move(box["x"] + 263, box["y"] + 142, steps=6)
            page.mouse.up()
            assert before != el("#canvas").screenshot()
            el("#palette").click()
            el("#cams").click()
            el("#reset").click()
            el("#all").click()
            el(".class").first.click()
            expect(el(".class").first).to_have_attribute("aria-pressed", "false")
            with page.expect_download() as save:
                el("#ply").click()
            assert save.value.path().read_bytes().startswith(b"ply\nformat ascii")
        el("#strip button").first.click()
        expect(el("h1")).to_have_text("Aufnahme")
        el("[data-mode=mask]").click()
        expect(el("h1")).to_have_text("Segmentierung")
        el("[data-mode=depth]").click()
        expect(el("#scale")).to_be_visible()
        el("#measure").click()
        for x in [340, 462]:
            el("canvas").click(position={"x": x, "y": 225})
        expect(el("#reading")).to_contain_text("Abstand A–B")
        page.keyboard.press("Escape")
        expect(el("#measure")).to_have_attribute("aria-pressed", "false")
        with page.expect_download() as saved:
            el("#json").click()
        assert json.loads(saved.value.path().read_text())["mode"] == (
            "monocular" if single else "multiview"
        )
        page.set_viewport_size({"width": 390, "height": 844})
        for item in el("nav button:visible").all():
            item.click()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors and not network, (errors, network)
        browser.close()
        print("Desktop, phone, measurement and export passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--shot")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    check(args.file, args.shot, args.single)
