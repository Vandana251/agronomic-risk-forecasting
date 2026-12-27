from __future__ import annotations

import asyncio
import base64
import io
import json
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
from PIL import Image, ImageDraw, ImageFont
import websockets

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "review.html"
OUT_MP4 = ROOT / "Calibo_UC04_Demo.mp4"

W, H = 1920, 1080
FPS = 30

EDGE_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def load_font(size: int, bold: bool = False, mono: bool = False):
    candidates = []
    if mono:
        candidates += [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"]
    elif bold:
        candidates += [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
    else:
        candidates += [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


FONT_H1 = load_font(54, bold=True)
FONT_H2 = load_font(28, bold=False)
FONT_PILL = load_font(22, bold=True)
FONT_CAP_TITLE = load_font(23, bold=True)
FONT_CAP_SUB = load_font(18, bold=False)
FONT_MONO = load_font(22, bold=True, mono=True)
FONT_SM = load_font(17, bold=False)


def make_title_slide() -> np.ndarray:
    img = Image.new("RGB", (W, H), (9, 16, 19))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle ambient glow bands
    draw.ellipse((-180, -180, 900, 720), fill=(16, 185, 129, 28))
    draw.ellipse((1100, 380, 2120, 1260), fill=(6, 182, 212, 24))

    # Top badge
    draw.rounded_rectangle((140, 190, 610, 238), radius=24, fill=(16, 185, 129, 36), outline=(16, 185, 129, 140), width=2)
    draw.text((166, 200), "AGRONOMIC RISK  ·  ML DECISION SYSTEM", font=FONT_CAP_SUB, fill=(110, 231, 183))

    # Main Title
    draw.text((140, 275), "Agronomic Crop Stress &", font=FONT_H1, fill=(232, 241, 242))
    draw.text((140, 345), "Yield-Risk Command Center", font=FONT_H1, fill=(16, 185, 129))
    draw.text(
        (140, 445),
        "500,000 Raw JSON Deliveries  →  468,421 Eligible Observations  →  70,263 Priority Reviews",
        font=FONT_H2,
        fill=(182, 202, 207),
    )

    # 4 metric cards
    cards = [
        ("Selected Model", "Config B", "0.677 Temporal ROC-AUC", (16, 185, 129)),
        ("15% Review Cap", "1.46M Saved", "277k–296k Forward Test", (6, 182, 212)),
        ("Security Audits", "28 / 28 Pass", "0.0 Prompt-Injection Shift", (139, 92, 246)),
        ("Release Gate", "DEFER USE", "0.88% Severe-Loss Coverage", (239, 68, 68)),
    ]
    cx = 140
    cw = 390
    gap = 28
    for title, val, sub, col in cards:
        draw.rounded_rectangle((cx, 545, cx + cw, 725), radius=16, fill=(18, 30, 36, 245), outline=(35, 56, 66, 255), width=2)
        draw.rectangle((cx + 2, 547, cx + cw - 2, 552), fill=col + (220,))
        draw.text((cx + 24, 572), title.upper(), font=FONT_SM, fill=(141, 167, 174))
        draw.text((cx + 24, 608), val, font=load_font(38, bold=True), fill=col)
        draw.text((cx + 24, 668), sub, font=FONT_SM, fill=(182, 202, 207))
        cx += cw + gap

    draw.text((140, 820), "6-Tab Interactive Walkthrough  ·  Zero-Backend Offline Analytics  ·  Honest Governance", font=FONT_CAP_SUB, fill=(141, 167, 174))
    return np.asarray(img)


def make_closing_slide() -> np.ndarray:
    img = Image.new("RGB", (W, H), (9, 16, 19))
    draw = ImageDraw.Draw(img, "RGBA")

    draw.ellipse((150, -140, 1250, 760), fill=(16, 185, 129, 25))
    draw.ellipse((900, 420, 2050, 1260), fill=(6, 182, 212, 24))

    draw.text((140, 220), "Explore the Code & Interactive Dashboard", font=FONT_H1, fill=(232, 241, 242))
    draw.text(
        (140, 305),
        "Full reproducible 5-notebook ML pipeline, 38 failure tests, 28 injection audits & 6-tab viewer",
        font=FONT_H2,
        fill=(182, 202, 207),
    )

    boxes = [
        ("GITHUB REPOSITORY (MAIN BRANCH)", "https://github.com/Vandana251/agronomic-risk-forecasting", (16, 185, 129)),
        ("LIVE INTERACTIVE DASHBOARD", "https://vandana251.github.io/agronomic-risk-forecasting/review.html", (6, 182, 212)),
    ]
    y = 415
    for lbl, url, col in boxes:
        draw.rounded_rectangle((140, y, 1720, y + 135), radius=16, fill=(18, 30, 36, 245), outline=col + (160,), width=2)
        draw.text((175, y + 24), lbl, font=FONT_SM, fill=col)
        draw.text((175, y + 62), url, font=load_font(31, bold=True, mono=True), fill=(232, 241, 242))
        y += 170

    draw.text(
        (140, 815),
        "Built with Python · scikit-learn · pandas · pyarrow · Custom Zero-Dependency SVG/HTML5 UI",
        font=FONT_CAP_SUB,
        fill=(141, 167, 174),
    )
    return np.asarray(img)


def add_caption_overlay(frame_rgb: np.ndarray, step_tag: str, title: str, subtitle: str) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    box_w = 880
    box_h = 84
    bx, by = 28, H - box_h - 24
    draw.rounded_rectangle((bx, by, bx + box_w, by + box_h), radius=14, fill=(9, 16, 19, 228), outline=(16, 185, 129, 190), width=2)
    draw.rounded_rectangle((bx + 14, by + 16, bx + 114, by + 44), radius=8, fill=(16, 185, 129, 45), outline=(16, 185, 129, 180), width=1)
    draw.text((bx + 26, by + 19), step_tag, font=load_font(16, bold=True, mono=True), fill=(110, 231, 183))
    draw.text((bx + 130, by + 15), title, font=FONT_CAP_TITLE, fill=(238, 246, 247))
    draw.text((bx + 18, by + 51), subtitle, font=FONT_CAP_SUB, fill=(182, 202, 207))

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(combined)


class CDPClient:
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

    async def eval_js(self, expr: str):
        res = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return res.get("result", {}).get("value")

    async def screenshot(self) -> np.ndarray:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.Resampling.LANCZOS)
        return np.asarray(im)


async def capture_scenes() -> list[tuple[np.ndarray, float, tuple[str, str, str] | None]]:
    exe = next((p for p in EDGE_PATHS if Path(p).exists()), None)
    assert exe is not None, "Edge/Chrome not found"

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = partial(QuietHandler, directory=str(ROOT))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    http_port = httpd.server_address[1]
    Thread(target=httpd.serve_forever, daemon=True).start()

    udir = tempfile.mkdtemp(prefix="uc04_vid_")
    port = 9248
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

    print(f"Launching {Path(exe).name} on port {port} -> {url}", flush=True)
    ws_url = None
    for attempt in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                tabs = json.loads(r.read())
                page_tabs = [t for t in tabs if t.get("type") == "page"]
                if page_tabs:
                    ws_url = page_tabs[0]["webSocketDebuggerUrl"]
                    break
        except Exception:
            time.sleep(0.25)

    assert ws_url, "Failed to obtain CDP WebSocket URL"
    print(f"Connected CDP: {ws_url}", flush=True)
    scenes: list[tuple[np.ndarray, float, tuple[str, str, str] | None]] = []

    try:
        async with CDPClient(ws_url) as cdp:
            ping = await cdp.eval_js("1+1")
            print(f"CDP eval ping={ping}, navigating to {url}...", flush=True)
            await cdp.call("Page.navigate", {"url": url})

            print("Waiting for dashboard DOM boot...", flush=True)
            for k in range(120):
                ready = await cdp.eval_js("Boolean(document.querySelector('#globalKpis .kpi-card') && document.querySelector('#chartHeatmap .hm-cell'))")
                if ready:
                    print(f"DOM ready after {k*0.25:.1f}s", flush=True)
                    break
                await asyncio.sleep(0.25)
            await asyncio.sleep(0.6)

            # 1. Overview top
            print("Capturing scene 1...", flush=True)
            img1 = await cdp.screenshot()
            scenes.append((img1, 3.0, ("TAB 1/6", "Executive Overview · 468,421 Eligible Pool", "Live daily timeline, Farm×Crop risk matrix, 468k risk histogram & sensor drivers")))

            # 2. Overview interactive heatmap slice G02 x maize
            print("Capturing scene 2...", flush=True)
            await cdp.eval_js("toggleHeatmapCell('G02','maize')")
            await asyncio.sleep(0.35)
            img2 = await cdp.screenshot()
            scenes.append((img2, 2.5, ("TAB 1/6", "Interactive Slice Filter · Farm G02 × Maize", "KPIs, daily concentration & evidence breakdown recalculate instantly in-browser")))

            # 3. Overview scrolled to Cluster Segmentation & Tail Collapse
            print("Capturing scene 3...", flush=True)
            await cdp.eval_js("resetGlobalFilters(); window.scrollTo(0, 1080);")
            await asyncio.sleep(0.35)
            img3 = await cdp.screenshot()
            scenes.append((img3, 2.8, ("TAB 1/6", "Critical Risk Discovery · Tail Coverage Collapse", "Plot Group 2 (0% recall) & nominal 90% loss interval dropping to 0.88% for ≥20% loss")))

            # 4. Tab 2: Queue & Triage Workspace
            print("Capturing scene 4...", flush=True)
            await cdp.eval_js("window.scrollTo(0,0); switchTab('queue');")
            await asyncio.sleep(0.55)
            img4 = await cdp.screenshot()
            scenes.append((img4, 3.0, ("TAB 2/6", "Queue & Triage Workspace · 70,263 Priority Reviews", "Top-ranked record inspector with Cost Waterfall, median diffs & plot history")))

            # 5. Select multi-visit plot & click Verify (V)
            print("Capturing scene 5...", flush=True)
            await cdp.eval_js("document.querySelector('#qBody tr:nth-child(3)').click();")
            await asyncio.sleep(0.25)
            await cdp.eval_js("document.querySelector('#qDetail .t-verified').click();")
            await asyncio.sleep(0.35)
            img5 = await cdp.screenshot()
            scenes.append((img5, 2.8, ("TAB 2/6", "Live Analyst Triage & Plot Sparkline", "Local persistence (Verify / Escalate / Dismiss) + multi-visit trajectory view")))

            # 6. Switch cohort to Forward Temporal (12,973)
            print("Capturing scene 6...", flush=True)
            await cdp.eval_js("setCohort('forward');")
            await asyncio.sleep(0.4)
            img6 = await cdp.screenshot()
            scenes.append((img6, 2.3, ("TAB 2/6", "Forward Temporal Cohort · 12,973 Time-Separated Rows", "Compare historical cross-fit replay against strict future-date holdout")))

            # 7. Tab 3: Cost & Capacity Simulator (default 15%)
            print("Capturing scene 7...", flush=True)
            await cdp.eval_js("setCohort('replay'); window.scrollTo(0,0); switchTab('simulator');")
            await asyncio.sleep(0.45)
            img7 = await cdp.screenshot()
            scenes.append((img7, 2.2, ("TAB 3/6", "Cost & Capacity Simulator · Baseline (15% Cap)", "Real-time ROI frontier across 1%–50% inspection capacity on held-out splits")))

            # 8. Simulator animated: 25% cap + C_miss = 90
            print("Capturing scene 8...", flush=True)
            await cdp.eval_js("el('simCap').value=25; el('simMiss').value=90; renderSimulator();")
            await asyncio.sleep(0.3)
            img8 = await cdp.screenshot()
            scenes.append((img8, 2.0, ("TAB 3/6", "What-If Scenario · 25% Capacity & 90-Unit Miss Charge", "Instant recalculation of optimal ROI cap, TP/FP/FN & cost reduction")))

            # 9. Simulator animated: 10% cap + Unseen Plots
            print("Capturing scene 9...", flush=True)
            await cdp.eval_js("el('simSplit').value='unseen'; el('simCap').value=10; el('simMiss').value=60; renderSimulator();")
            await asyncio.sleep(0.3)
            img9 = await cdp.screenshot()
            scenes.append((img9, 2.0, ("TAB 3/6", "Spatial Holdout · Unseen Plots (91,401 Labelled)", "Evaluate cost stability on 3,920 completely unseen farms & plots")))

            # 10. Tab 4: Models & Subgroup Fairness
            print("Capturing scene 10...", flush=True)
            await cdp.eval_js("window.scrollTo(0,0); switchTab('models');")
            await asyncio.sleep(0.45)
            img10 = await cdp.screenshot()
            scenes.append((img10, 2.6, ("TAB 4/6", "Multimodal Ablation (A→B→C→D) & Platt Calibration", "Config B selected for best generalization vs feature complexity & runtime")))

            # 11. Tab 4 scrolled to Subgroup Fairness
            print("Capturing scene 11...", flush=True)
            await cdp.eval_js("el('abMetric').value='brier'; el('calSplit').value='unseen'; renderModels(); window.scrollTo(0, 780);")
            await asyncio.sleep(0.35)
            img11 = await cdp.screenshot()
            scenes.append((img11, 2.6, ("TAB 4/6", "Subgroup Error & Fairness Audit (68 Slices)", "Surfaces Group 2 (0.0% recall) and severe-loss undercoverage transparently")))

            # 12. Tab 5: Data Quality & Pipeline
            print("Capturing scene 12...", flush=True)
            await cdp.eval_js("window.scrollTo(0,0); switchTab('pipeline');")
            await asyncio.sleep(0.45)
            img12 = await cdp.screenshot()
            scenes.append((img12, 2.6, ("TAB 5/6", "500k Data Quality & Pipeline Benchmarks", "Deterministic reconciliation funnel, 29 anomaly checks & 99.68s runtime audit")))

            # 13. Tab 6: Readiness, Failures & Security (Dark)
            print("Capturing scene 13...", flush=True)
            await cdp.eval_js("window.scrollTo(0,0); switchTab('readiness');")
            await asyncio.sleep(0.45)
            img13 = await cdp.screenshot()
            scenes.append((img13, 2.8, ("TAB 6/6", "Readiness Gates & 28/28 Prompt-Injection Isolation", "Formal Defer recommendation, 38 corruption tests & zero adversarial drift")))

            # 14. Light Mode toggle showcase
            print("Capturing scene 14...", flush=True)
            await cdp.eval_js("toggleTheme(); window.scrollTo(0,0); switchTab('overview');")
            await asyncio.sleep(0.45)
            img14 = await cdp.screenshot()
            scenes.append((img14, 2.3, ("THEME", "Dual-Theme Polish · Light & Dark Mode", "Zero external CDNs — runs completely standalone in browser or GitHub Pages")))

    finally:
        httpd.shutdown()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return scenes


def build_video():
    print("Capturing live headless Edge frames from review.html...", flush=True)
    raw_scenes = asyncio.run(capture_scenes())

    timeline: list[tuple[np.ndarray, float]] = []
    timeline.append((make_title_slide(), 3.6))
    for frame, dur, cap in raw_scenes:
        styled = add_caption_overlay(frame, *cap) if cap else frame
        timeline.append((styled, dur))
    timeline.append((make_closing_slide(), 4.2))

    fade_frames = int(0.35 * FPS)
    print(f"Encoding {len(timeline)} scenes to {OUT_MP4.name} at {W}x{H} @ {FPS}fps...", flush=True)

    writer = imageio.get_writer(
        str(OUT_MP4),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=8,
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )

    try:
        for idx, (frame, dur) in enumerate(timeline):
            total_f = max(1, int(round(dur * FPS)))
            hold_f = total_f - (fade_frames if idx < len(timeline) - 1 else 0)
            for _ in range(max(1, hold_f)):
                writer.append_data(frame)
            if idx < len(timeline) - 1:
                nxt = timeline[idx + 1][0]
                f0 = frame.astype(np.float32)
                f1 = nxt.astype(np.float32)
                for k in range(1, fade_frames + 1):
                    alpha = k / (fade_frames + 1)
                    blended = np.clip((1.0 - alpha) * f0 + alpha * f1, 0, 255).astype(np.uint8)
                    writer.append_data(blended)
    finally:
        writer.close()

    total_sec = sum(d for _, d in timeline)
    print(f"Done! Created {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MiB, ~{total_sec:.1f}s)", flush=True)


if __name__ == "__main__":
    build_video()
