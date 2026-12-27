from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import subprocess
import tempfile
import time
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import websockets

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
OUT_MP4 = WORKSPACE_ROOT / "Agronomic_Risk_Demo.mp4"

W, H = 1920, 1080
CAPTURE_FPS = 15
OUT_FPS = 30  # 2x hold -> crisp 30fps MP4

CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def draw_cursor(frame_rgb: np.ndarray, x: float, y: float, clicking: bool = False) -> np.ndarray:
    """Composite a crisp Windows-style pointer cursor (and click ripple if clicking) at (x, y)."""
    img = Image.fromarray(frame_rgb).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    ix, iy = int(round(x)), int(round(y))

    if clicking:
        d.ellipse((ix - 18, iy - 18, ix + 18, iy + 18), outline=(16, 185, 129, 220), width=3)
        d.ellipse((ix - 9, iy - 9, ix + 9, iy + 9), fill=(16, 185, 129, 90))

    # Classic arrow polygon (scaled cleanly for 1080p)
    pts = [
        (ix, iy),
        (ix, iy + 24),
        (ix + 6, iy + 18),
        (ix + 11, iy + 28),
        (ix + 15, iy + 26),
        (ix + 10, iy + 16),
        (ix + 18, iy + 16),
    ]
    # Soft shadow
    sh = [(px + 2, py + 2) for px, py in pts]
    d.polygon(sh, fill=(0, 0, 0, 110))
    # White pointer with dark outline
    d.polygon(pts, fill=(255, 255, 255, 255), outline=(15, 23, 28, 255))

    out = Image.alpha_composite(img, ov).convert("RGB")
    return np.asarray(out)


class CDP:
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.ws = None
        self.msg_id = 0

    async def __aenter__(self):
        self.ws = await websockets.connect(self.ws_url, max_size=50 * 1024 * 1024)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self.ws:
            await self.ws.close()

    async def call(self, method: str, params: dict | None = None):
        self.msg_id += 1
        cid = self.msg_id
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), timeout=60)
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error on {method}: {msg['error']}")
                return msg.get("result", {})

    async def js(self, expr: str):
        res = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return res.get("result", {}).get("value")

    async def rect(self, selector: str) -> tuple[float, float, float, float]:
        r = await self.js(
            f"(() => {{ const el = document.querySelector({json.dumps(selector)}); "
            f"if(!el) return null; const b = el.getBoundingClientRect(); "
            f"return [b.left, b.top, b.width, b.height]; }})()"
        )
        assert r is not None, f"Selector not found: {selector}"
        return float(r[0]), float(r[1]), float(r[2]), float(r[3])

    async def center(self, selector: str) -> tuple[float, float]:
        x, y, w, h = await self.rect(selector)
        return x + w / 2.0, y + h / 2.0

    async def mouse_move(self, x: float, y: float):
        await self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y, "button": "none"})

    async def mouse_down(self, x: float, y: float):
        await self.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})

    async def mouse_up(self, x: float, y: float):
        await self.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})

    async def shot(self) -> np.ndarray:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.Resampling.LANCZOS)
        return np.asarray(im)


class Recorder:
    def __init__(self, cdp: CDP):
        self.cdp = cdp
        self.cx = 960.0
        self.cy = 540.0
        self.frames: list[np.ndarray] = []

    async def snap(self, clicking: bool = False, repeat: int = 1):
        raw = await self.cdp.shot()
        painted = draw_cursor(raw, self.cx, self.cy, clicking=clicking)
        for _ in range(repeat):
            self.frames.append(painted)

    async def pause(self, seconds: float):
        steps = max(1, int(round(seconds * CAPTURE_FPS)))
        await self.snap(clicking=False, repeat=steps)

    async def glide(self, tx: float, ty: float, duration: float = 0.55):
        steps = max(2, int(round(duration * CAPTURE_FPS)))
        sx, sy = self.cx, self.cy
        for i in range(1, steps + 1):
            t = i / steps
            # Smoothstep easing with slight human arc
            e = t * t * (3.0 - 2.0 * t)
            arc = math.sin(t * math.pi) * 10.0
            self.cx = sx + (tx - sx) * e
            self.cy = sy + (ty - sy) * e + arc
            await self.cdp.mouse_move(self.cx, self.cy)
            await self.snap(clicking=False, repeat=1)
        self.cx, self.cy = tx, ty

    async def move_to(self, selector: str, duration: float = 0.55, ox: float = 0.0, oy: float = 0.0):
        tx, ty = await self.cdp.center(selector)
        await self.glide(tx + ox, ty + oy, duration=duration)

    async def click(self, selector: str | None = None, duration: float = 0.55, settle: float = 0.35):
        if selector is not None:
            await self.move_to(selector, duration=duration)
        await self.cdp.mouse_down(self.cx, self.cy)
        await self.snap(clicking=True, repeat=2)
        await self.cdp.mouse_up(self.cx, self.cy)
        await asyncio.sleep(0.08)
        await self.pause(settle)

    async def scroll_to(self, target_y: float, duration: float = 0.7):
        start_y = float(await self.cdp.js("window.scrollY"))
        steps = max(3, int(round(duration * CAPTURE_FPS)))
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3.0 - 2.0 * t)
            cur = start_y + (target_y - start_y) * e
            await self.cdp.js(f"window.scrollTo(0, {cur:.1f})")
            await self.snap(clicking=False, repeat=1)

    async def type_text(self, selector: str, text: str):
        await self.click(selector, duration=0.45, settle=0.15)
        for ch in text:
            await self.cdp.call("Input.insertText", {"text": ch})
            await self.cdp.js(f"document.querySelector({json.dumps(selector)}).dispatchEvent(new Event('input', {{bubbles:true}}))")
            await self.snap(clicking=False, repeat=2)
        await self.pause(0.45)

    async def drag_slider(self, selector: str, from_frac: float, to_frac: float, duration: float = 0.7):
        x, y, w, h = await self.cdp.rect(selector)
        sx = x + 8 + (w - 16) * from_frac
        tx = x + 8 + (w - 16) * to_frac
        sy = y + h / 2.0
        await self.glide(sx, sy, duration=0.45)
        await self.cdp.mouse_down(sx, sy)
        await self.snap(clicking=True, repeat=1)
        steps = max(4, int(round(duration * CAPTURE_FPS)))
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3.0 - 2.0 * t)
            nx = sx + (tx - sx) * e
            self.cx, self.cy = nx, sy
            await self.cdp.mouse_move(nx, sy)
            # Also sync exact value on input[type=range] cleanly
            await self.cdp.js(
                f"(() => {{ const el = document.querySelector({json.dumps(selector)}); "
                f"const min=Number(el.min), max=Number(el.max), step=Number(el.step||1); "
                f"const raw = min + (max-min)*({from_frac + (to_frac - from_frac)*e:.4f}); "
                f"el.value = Math.round(raw/step)*step; "
                f"el.dispatchEvent(new Event('input', {{bubbles:true}})); }})()"
            )
            await self.snap(clicking=True, repeat=1)
        await self.cdp.mouse_up(self.cx, self.cy)
        await self.pause(0.35)


async def record_session() -> list[np.ndarray]:
    exe = next((p for p in CHROME_PATHS if Path(p).exists()), None)
    assert exe is not None, "Chrome/Edge not found"

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
    http_port = httpd.server_address[1]
    Thread(target=httpd.serve_forever, daemon=True).start()

    udir = tempfile.mkdtemp(prefix="uc04_human_")
    port = 9251
    url = f"http://127.0.0.1:{http_port}/review.html"

    proc = subprocess.Popen(
        [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-default-apps",
            "--no-first-run",
            "--disable-background-networking",
            f"--remote-debugging-port={port}",
            "--remote-allow-origins=*",
            f"--user-data-dir={udir}",
            f"--window-size={W},{H}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ws_url = None
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                tabs = json.loads(r.read())
                page_tabs = [t for t in tabs if t.get("type") == "page"]
                if page_tabs:
                    ws_url = page_tabs[0]["webSocketDebuggerUrl"]
                    break
        except Exception:
            time.sleep(0.25)

    assert ws_url, "Failed to get CDP URL"
    print(f"Recording natural screen session from {url}...", flush=True)

    try:
        async with CDP(ws_url) as cdp:
            await cdp.call("Page.navigate", {"url": url})
            for _ in range(120):
                ready = await cdp.js("Boolean(document.querySelector('#globalKpis .kpi-card') && document.querySelector('#chartHeatmap .hm-cell'))")
                if ready:
                    break
                await asyncio.sleep(0.2)
            await asyncio.sleep(0.5)

            rec = Recorder(cdp)
            rec.cx, rec.cy = 340.0, 220.0
            await cdp.mouse_move(rec.cx, rec.cy)

            # 1. Pause briefly on Overview
            print("Scene 1: Overview & timeline hover", flush=True)
            await rec.pause(1.2)

            # Hover over timeline chart bars to trigger real tooltip
            tl_x, tl_y, tl_w, tl_h = await cdp.rect("#chartTimeline svg")
            await rec.glide(tl_x + tl_w * 0.42, tl_y + tl_h * 0.55, duration=0.65)
            await rec.pause(0.8)
            await rec.glide(tl_x + tl_w * 0.78, tl_y + tl_h * 0.48, duration=0.65)
            await rec.pause(0.8)

            # Click heatmap cell G02 x maize
            print("Scene 2: Heatmap slice filter", flush=True)
            await rec.click('#chartHeatmap .hm-cell[onclick*="G02"][onclick*="maize"]', duration=0.6, settle=1.1)
            await rec.click("#ovFilters button.pill-btn", duration=0.5, settle=0.6)

            # Smooth scroll down to Cluster Segmentation & Tail Collapse
            print("Scene 3: Scroll to Cluster Segmentation & Tail Collapse", flush=True)
            await rec.scroll_to(860, duration=0.9)
            await rec.pause(1.6)
            await rec.scroll_to(0, duration=0.65)

            # 2. Tab 2: Queue & Triage Workspace
            print("Scene 4: Queue & Triage Workspace", flush=True)
            await rec.click('button[data-tab="queue"]', duration=0.55, settle=0.9)

            # Click 3rd row in table to view multi-visit plot trajectory
            await rec.click("#qBody tr:nth-child(3)", duration=0.5, settle=0.9)
            # Click Verify button in Inspector
            await rec.click("#qDetail .t-verified", duration=0.55, settle=0.9)

            # Search plot ID briefly
            await rec.type_text("#qSearch", "PL007")
            await cdp.js("el('qSearch').value=''; el('qSearch').dispatchEvent(new Event('input'));")
            await rec.pause(0.4)

            # Switch to Forward Temporal cohort then back
            print("Scene 5: Cohort switch", flush=True)
            await rec.click("#cohortForward", duration=0.55, settle=1.1)
            await rec.click("#cohortReplay", duration=0.5, settle=0.5)

            # 3. Tab 3: Cost & Capacity Simulator
            print("Scene 6: Cost & Capacity Simulator", flush=True)
            await rec.click('button[data-tab="simulator"]', duration=0.55, settle=0.9)
            # Drag capacity slider from 15% -> 28% -> 10%
            await rec.drag_slider("#simCap", (15 - 1) / 49.0, (28 - 1) / 49.0, duration=0.8)
            await rec.pause(0.6)
            await rec.drag_slider("#simMiss", (60 - 10) / 140.0, (96 - 10) / 140.0, duration=0.7)
            await rec.pause(0.8)
            await rec.click("#tab-simulator button.pill-btn", duration=0.5, settle=0.5)

            # 4. Tab 4: Models & Subgroup Fairness
            print("Scene 7: Models & Calibration", flush=True)
            await rec.click('button[data-tab="models"]', duration=0.55, settle=0.9)
            await rec.move_to("#chartCalibration svg circle.cal-pt:nth-of-type(3)", duration=0.6)
            await rec.pause(0.9)
            await rec.scroll_to(650, duration=0.8)
            await rec.pause(1.3)
            await rec.scroll_to(0, duration=0.55)

            # 5. Tab 5: Data Quality & Pipeline
            print("Scene 8: Data Quality & Pipeline", flush=True)
            await rec.click('button[data-tab="pipeline"]', duration=0.55, settle=1.2)

            # 6. Tab 6: Readiness, Failures & Security + Light Mode toggle
            print("Scene 9: Readiness & Theme Toggle", flush=True)
            await rec.click('button[data-tab="readiness"]', duration=0.55, settle=1.3)
            await rec.click("#themeBtn", duration=0.6, settle=0.9)
            await rec.click('button[data-tab="overview"]', duration=0.5, settle=1.2)

            return rec.frames
    finally:
        httpd.shutdown()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    frames = asyncio.run(record_session())
    hold = OUT_FPS // CAPTURE_FPS
    total_sec = (len(frames) * hold) / OUT_FPS
    print(f"Encoding {len(frames)} captured frames (~{total_sec:.1f}s @ {OUT_FPS}fps) -> {OUT_MP4}", flush=True)
    writer = imageio.get_writer(
        str(OUT_MP4),
        fps=OUT_FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=8,
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    try:
        for fr in frames:
            for _ in range(hold):
                writer.append_data(fr)
    finally:
        writer.close()
    print(f"Done! {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MiB, ~{total_sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
