#!/usr/bin/env python3
"""
OpenRad ER — Automated Highlight Video Director (Playwright CDP + FFmpeg)
=========================================================================
Records a crisp 1080p highlight reel of the live OpenRad ER pipeline with:
  - Vector-sharp native CSS camera close-ups & smooth pans (zero pixelation)
  - Smooth virtual cursor & click ripple animations
  - Minimalist dark-glass storyboard captions (optional, outside zoomed body)
  - High-quality CDP screencast capture -> single-pass FFmpeg H.264 encoding
  - Automatic speed-ramping (fast-forwards GPU wait, 1x on highlights)
  - Zero extra browser/ffmpeg downloads (uses system Chrome + FFmpeg)

Usage:
  uv run --with playwright python3 scripts/record_demo.py
  uv run --with playwright python3 scripts/record_demo.py --images 3 --gif
  uv run --with playwright python3 scripts/record_demo.py --no-captions --thinking
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from playwright.sync_api import CDPSession, Page, sync_playwright


DIRECTOR_OVERLAY_JS = r"""
(() => {
  if (window.__openradDirector) return;

  const style = document.createElement('style');
  style.id = 'openrad-director-style';
  style.textContent = `
    html { background: #000000 !important; overflow: hidden !important; }
    body {
      transform-origin: 0 0 !important;
      will-change: transform;
    }
    #demo-cursor {
      position: fixed;
      left: -40px;
      top: -40px;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: rgba(56, 189, 248, 0.25);
      border: 2px solid #38bdf8;
      box-shadow: 0 0 14px rgba(56, 189, 248, 0.75);
      transform: translate(-50%, -50%);
      pointer-events: none;
      z-index: 2147483646;
      opacity: 0;
      transition: left 0.55s cubic-bezier(0.22, 1, 0.36, 1),
                  top 0.55s cubic-bezier(0.22, 1, 0.36, 1),
                  opacity 0.25s ease,
                  transform 0.15s ease;
    }
    #demo-cursor.visible { opacity: 1; }
    #demo-cursor.clicking { transform: translate(-50%, -50%) scale(0.75); }
    .demo-ripple {
      position: fixed;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      border: 2px solid #38bdf8;
      transform: translate(-50%, -50%) scale(0.6);
      opacity: 0.95;
      pointer-events: none;
      z-index: 2147483645;
      animation: demoRipple 0.55s ease-out forwards;
    }
    @keyframes demoRipple {
      to { transform: translate(-50%, -50%) scale(3.2); opacity: 0; }
    }
    #demo-caption {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      padding: 44px 48px 26px 48px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 6px;
      background: linear-gradient(to top, rgba(0, 0, 0, 0.90) 0%, rgba(0, 0, 0, 0.62) 60%, rgba(0, 0, 0, 0) 100%);
      color: #ffffff;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      text-align: center;
      pointer-events: none;
      z-index: 2147483647;
      opacity: 0;
      transform: translateY(12px);
      transition: opacity 0.35s ease, transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    }
    #demo-caption.show {
      opacity: 1;
      transform: translateY(0);
    }
    #demo-caption.top {
      bottom: auto;
      top: 52px;
      padding: 18px 48px 42px 48px;
      background: linear-gradient(to bottom, rgba(0, 0, 0, 0.90) 0%, rgba(0, 0, 0, 0.58) 65%, rgba(0, 0, 0, 0) 100%);
    }
    #demo-caption .cap-title {
      font-size: 40px;
      font-weight: 800;
      letter-spacing: -0.9px;
      color: #ffffff;
      line-height: 1.12;
      text-shadow: 0 4px 24px rgba(0, 0, 0, 0.95), 0 2px 6px rgba(0, 0, 0, 0.95);
    }
    #demo-caption .cap-sub {
      font-size: 23px;
      font-weight: 600;
      color: #e2e8f0;
      line-height: 1.25;
      max-width: 1440px;
      text-shadow: 0 3px 16px rgba(0, 0, 0, 0.95), 0 1px 4px rgba(0, 0, 0, 0.95);
    }
    #demo-speed-pill {
      position: fixed;
      right: 26px;
      top: 68px;
      padding: 6px 14px;
      border-radius: 999px;
      background: rgba(10, 10, 12, 0.92);
      border: 1.5px solid rgba(251, 191, 36, 0.65);
      color: #fde68a;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 16px;
      font-weight: 800;
      z-index: 2147483647;
      pointer-events: none;
      opacity: 0;
      transition: opacity 0.25s ease;
    }
    #demo-speed-pill.show { opacity: 1; }
  `;
  document.documentElement.appendChild(style);

  const cursor = document.createElement('div');
  cursor.id = 'demo-cursor';
  document.documentElement.appendChild(cursor);

  const caption = document.createElement('div');
  caption.id = 'demo-caption';
  caption.innerHTML = '<div class="cap-title"></div><div class="cap-sub"></div>';
  document.documentElement.appendChild(caption);

  const speedPill = document.createElement('div');
  speedPill.id = 'demo-speed-pill';
  document.documentElement.appendChild(speedPill);

  let currentScale = 1;
  let currentTx = 0;
  let currentTy = 0;

  function applyTransform(scale, tx, ty, durationMs) {
    currentScale = scale;
    currentTx = tx;
    currentTy = ty;
    document.body.style.transition = `transform ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1)`;
    document.body.style.transform = `translate3d(${tx}px, ${ty}px, 0) scale(${scale})`;
  }

  function unscaledRect(el) {
    const r = el.getBoundingClientRect();
    return {
      left: (r.left - currentTx) / currentScale,
      top: (r.top - currentTy) / currentScale,
      right: (r.right - currentTx) / currentScale,
      bottom: (r.bottom - currentTy) / currentScale,
    };
  }

  window.__openradDirector = {
    focusSelectors(selectors, scale = 1.75, durationMs = 1100, offsetX = 0, offsetY = 0) {
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      let found = 0;
      for (const sel of selectors) {
        const el = document.querySelector(sel);
        if (!el) continue;
        const r = unscaledRect(el);
        minX = Math.min(minX, r.left);
        minY = Math.min(minY, r.top);
        maxX = Math.max(maxX, r.right);
        maxY = Math.max(maxY, r.bottom);
        found++;
      }
      if (!found) return;
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      let tx = vw / 2 - cx * scale + offsetX;
      let ty = vh / 2 - cy * scale + offsetY;
      const minTx = vw - vw * scale;
      const minTy = vh - vh * scale;
      tx = Math.min(0, Math.max(minTx, tx));
      ty = Math.min(0, Math.max(minTy, ty));
      applyTransform(scale, tx, ty, durationMs);
    },

    focusPoint(normX, normY, scale = 1.65, durationMs = 1100) {
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      let tx = vw / 2 - (normX * vw) * scale;
      let ty = vh / 2 - (normY * vh) * scale;
      tx = Math.min(0, Math.max(vw - vw * scale, tx));
      ty = Math.min(0, Math.max(vh - vh * scale, ty));
      applyTransform(scale, tx, ty, durationMs);
    },

    resetCamera(durationMs = 950) {
      applyTransform(1, 0, 0, durationMs);
    },

    moveCursorTo(selector) {
      const el = document.querySelector(selector);
      if (!el) return null;
      const r = el.getBoundingClientRect();
      const x = r.left + r.width / 2;
      const y = r.top + r.height / 2;
      cursor.classList.add('visible');
      cursor.style.left = `${x}px`;
      cursor.style.top = `${y}px`;
      return { x, y };
    },

    hideCursor() {
      cursor.classList.remove('visible');
    },

    rippleAt(x, y) {
      cursor.classList.add('clicking');
      setTimeout(() => cursor.classList.remove('clicking'), 170);
      const rip = document.createElement('div');
      rip.className = 'demo-ripple';
      rip.style.left = `${x}px`;
      rip.style.top = `${y}px`;
      document.documentElement.appendChild(rip);
      setTimeout(() => rip.remove(), 600);
    },

    setCaption(step, title, subtitle = '', position = 'bottom') {
      if (!title) {
        caption.classList.remove('show');
        return;
      }
      caption.querySelector('.cap-title').textContent = title;
      const subEl = caption.querySelector('.cap-sub');
      subEl.textContent = subtitle || '';
      subEl.style.display = subtitle ? 'block' : 'none';
      caption.classList.toggle('top', position === 'top');
      caption.classList.add('show');
    },

    setSpeedBadge(text) {
      if (!text) {
        speedPill.classList.remove('show');
        return;
      }
      speedPill.textContent = text;
      speedPill.classList.add('show');
    }
  };
})();
"""


@dataclass
class Segment:
    label: str
    start: float
    end: float
    speed: float = 1.0


class ScreencastRecorder:
    """Captures high-quality JPEG frames via CDP Page.startScreencast with exact timestamps."""

    def __init__(self, cdp: CDPSession, frames_dir: Path, width: int, height: int, quality: int = 94) -> None:
        self.cdp = cdp
        self.frames_dir = frames_dir
        self.width = width
        self.height = height
        self.quality = quality
        self.frames: list[tuple[float, Path]] = []
        self.t0: float = 0.0
        self.active: bool = False

    def start(self) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.active = True

        def _on_frame(params: dict) -> None:
            if not self.active:
                return
            ts = time.monotonic() - self.t0
            sid = params.get("sessionId")
            data_b64 = params.get("data")
            if data_b64:
                fpath = self.frames_dir / f"f_{len(self.frames):06d}.jpg"
                fpath.write_bytes(base64.b64decode(data_b64))
                self.frames.append((ts, fpath))
            if sid is not None:
                try:
                    self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
                except Exception:
                    pass

        self.cdp.on("Page.screencastFrame", _on_frame)
        self.cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": self.quality,
                "maxWidth": self.width,
                "maxHeight": self.height,
                "everyNthFrame": 1,
            },
        )

    def now(self) -> float:
        return time.monotonic() - self.t0

    def stop(self) -> float:
        end_ts = self.now()
        self.active = False
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        return end_ts


def api_json(url: str, method: str = "GET", payload: dict | None = None, timeout: int = 15) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sleep_page(page: Page, seconds: float) -> None:
    """Use Playwright's event-loop wait so CDP screencast frames keep flowing smoothly."""
    if seconds > 0:
        page.wait_for_timeout(int(round(seconds * 1000)))


def ensure_director(page: Page) -> None:
    page.evaluate(DIRECTOR_OVERLAY_JS)


def set_caption(
    page: Page,
    enabled: bool,
    step: str,
    title: str,
    subtitle: str = "",
    position: str = "bottom",
) -> None:
    if not enabled:
        return
    ensure_director(page)
    page.evaluate(
        "([s, t, sub, p]) => window.__openradDirector.setCaption(s, t, sub, p)",
        [step, title, subtitle, position],
    )


def set_speed_badge(page: Page, text: str) -> None:
    ensure_director(page)
    page.evaluate("(t) => window.__openradDirector.setSpeedBadge(t)", text)


def smooth_click(page: Page, selector: str, pause_before: float = 0.55) -> None:
    ensure_director(page)
    pos = page.evaluate("(s) => window.__openradDirector.moveCursorTo(s)", selector)
    sleep_page(page, pause_before)
    if pos:
        page.evaluate("([x, y]) => window.__openradDirector.rippleAt(x, y)", [pos["x"], pos["y"]])
    page.click(selector)
    sleep_page(page, 0.25)


def wait_for_pipeline_condition(
    page: Page,
    base_url: str,
    predicate,
    timeout_sec: float,
    poll_interval: float = 0.65,
) -> dict:
    deadline = time.monotonic() + timeout_sec
    last_state: dict = {}
    while time.monotonic() < deadline:
        try:
            last_state = api_json(f"{base_url}/api/pipeline/state", timeout=5)
            if predicate(last_state):
                return last_state
        except Exception:
            pass
        sleep_page(page, poll_interval)
    return last_state


def speed_at(ts: float, segments: list[Segment]) -> float:
    for seg in segments:
        if seg.start <= ts < seg.end:
            return seg.speed
    return segments[-1].speed if segments else 1.0


def build_final_video(
    frames: list[tuple[float, Path]],
    total_end_ts: float,
    segments: list[Segment],
    out_mp4: Path,
    out_gif: Path | None,
    width: int,
    height: int,
    fps: int = 30,
) -> None:
    if not frames:
        raise RuntimeError("No screencast frames were captured!")

    # Build exact per-segment frame list so any cut gaps (e.g. dismissing first-run tooltips) are omitted cleanly
    concat_file = frames[0][1].parent / "frames_concat.txt"
    lines: list[str] = []
    out_duration = 0.0
    kept_count = 0
    last_frame_path: Path | None = None

    for seg in segments:
        if seg.end <= seg.start + 0.02:
            continue
        seg_frames: list[tuple[float, Path]] = []
        prior: Path | None = None
        for ts, fpath in frames:
            if ts <= seg.start:
                prior = fpath
            elif ts < seg.end:
                if prior is not None and not seg_frames:
                    seg_frames.append((seg.start, prior))
                seg_frames.append((ts, fpath))
            else:
                break
        if not seg_frames and prior is not None:
            seg_frames.append((seg.start, prior))
        for i, (ts, fpath) in enumerate(seg_frames):
            next_ts = seg_frames[i + 1][0] if i + 1 < len(seg_frames) else seg.end
            raw_dt = max(0.005, next_ts - ts)
            dur = max(0.008, raw_dt / seg.speed)
            out_duration += dur
            escaped = str(fpath).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            lines.append(f"duration {dur:.5f}")
            last_frame_path = fpath
            kept_count += 1

    if last_frame_path is None:
        raise RuntimeError("No frames matched any recorded segment!")
    last_escaped = str(last_frame_path).replace("'", "'\\''")
    lines.append(f"file '{last_escaped}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fade_out_start = max(0.5, out_duration - 0.65)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
        f"fps={fps},"
        f"fade=t=in:st=0:d=0.45,"
        f"fade=t=out:st={fade_out_start:.3f}:d=0.6,"
        f"format=yuv420p"
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    print(f"[FFmpeg] Encoding {kept_count} frames (~{out_duration:.1f}s @ {fps}fps) -> {out_mp4}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    if out_gif is not None:
        print(f"[FFmpeg] Rendering palette-optimized GIF -> {out_gif}")
        palette_path = out_mp4.with_suffix(".palette.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(out_mp4),
                "-vf",
                "fps=12,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff",
                str(palette_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(out_mp4),
                "-i",
                str(palette_path),
                "-lavfi",
                "fps=12,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                str(out_gif),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        palette_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Record automated close-up highlight video of OpenRad ER.")
    parser.add_argument("--url", default="http://localhost:8500", help="Dashboard URL (default: http://localhost:8500)")
    parser.add_argument("--images", type=int, default=3, help="Number of studies to run in the demo batch (1-10)")
    parser.add_argument("--thinking", action="store_true", help="Enable MedGemma thinking during demo")
    parser.add_argument("--no-reset", action="store_true", help="Do not reset PACS/reports before recording")
    parser.add_argument("--no-captions", action="store_true", help="Hide floating storyboard caption pills")
    parser.add_argument("--gif", action="store_true", help="Also generate a 960px GIF for GitHub README")
    parser.add_argument("--out", default="demo_output/openrad_highlights_1080p.mp4", help="Output MP4 path")
    parser.add_argument("--width", type=int, default=1920, help="Viewport width")
    parser.add_argument("--height", type=int, default=1080, help="Viewport height")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    captions = not args.no_captions
    batch_n = max(1, min(10, args.images))
    out_mp4 = Path(args.out).resolve()
    out_gif = out_mp4.with_name("openrad_highlights_readme.gif") if args.gif else None

    try:
        state0 = api_json(f"{base_url}/api/pipeline/state", timeout=8)
    except Exception as exc:
        print(f"ERROR: Could not reach {base_url} ({exc}). Is the OpenRad stack running?")
        return 1

    orig_thinking = bool((state0.get("gpu_health") or {}).get("thinking_enabled", True))
    print(f"[Director] Connected to {base_url} (original thinking={orig_thinking})")

    if not args.no_reset:
        print("[Director] Resetting lab for a clean-slate recording...")
        api_json(f"{base_url}/api/reset", method="POST", timeout=30)

    if orig_thinking != args.thinking:
        print(f"[Director] Setting thinking_enabled={args.thinking} for shoot...")
        api_json(f"{base_url}/api/inference/config", method="POST", payload={"enable_thinking": args.thinking})

    chrome_path = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome_path:
        print("ERROR: google-chrome / chromium binary not found in PATH.")
        return 1

    segments: list[Segment] = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="openrad_demo_"))
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=chrome_path,
                headless=True,
                args=[
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    f"--window-size={args.width},{args.height}",
                ],
            )
            context = browser.new_context(
                viewport={"width": args.width, "height": args.height},
                device_scale_factor=1,
            )
            page = context.new_page()
            cdp = context.new_cdp_session(page)

            # Load pipeline page cleanly before starting screencast
            page.goto(f"{base_url}/", wait_until="networkidle")
            page.wait_for_selector("#btn-run", timeout=15000)
            ensure_director(page)
            sleep_page(page, 0.5)

            rec = ScreencastRecorder(cdp, tmp_dir / "frames", args.width, args.height, quality=94)
            rec.start()

            def mark(label: str, start_t: float, speed: float = 1.0) -> float:
                now = rec.now()
                segments.append(Segment(label=label, start=start_t, end=now, speed=speed))
                print(f"  [Shot] {label:<26s} {start_t:6.2f}s -> {now:6.2f}s  ({speed:.1f}x, eff {(now-start_t)/speed:.1f}s)")
                return now

            # -----------------------------------------------------------------
            # SHOT 1: Establishing Wide Shot + Launch Batch
            # -----------------------------------------------------------------
            seg_start = rec.now()
            set_caption(
                page,
                captions,
                "01",
                "OpenRad ER — Local Shadow AI Pipeline",
                f"Launching {batch_n} virtual ER chest X-rays through a local PACS and AI lab",
            )
            sleep_page(page, 1.3)

            page.evaluate(
                """(n) => {
                  const s = document.getElementById('batch-slider');
                  s.value = String(n);
                  s.dispatchEvent(new Event('input', { bubbles: true }));
                }""",
                batch_n,
            )
            sleep_page(page, 0.4)
            smooth_click(page, "#btn-run", pause_before=0.6)
            page.evaluate("() => window.__openradDirector.hideCursor()")
            sleep_page(page, 1.8)
            seg_start = mark("wide_launch", seg_start, speed=1.0)

            # -----------------------------------------------------------------
            # SHOT 2: Close-Up on 3 X-Ray Rooms -> Orthanc PACS Server
            # Wait until PACS finishes receiving all studies before panning on!
            # -----------------------------------------------------------------
            set_caption(
                page,
                captions,
                "02",
                "Virtual X-Ray Rooms → Orthanc PACS",
                "Three simulated ER rooms send real 16-bit DICOM exams over C-STORE",
            )
            page.evaluate(
                "() => window.__openradDirector.focusSelectors(['#node-XRAY_ROOM_01','#node-XRAY_ROOM_03','#node-pacs'], 1.68, 1050, -30, 0)"
            )
            # Wait for all batch studies to finish uploading into Orthanc PACS
            wait_for_pipeline_condition(
                page,
                base_url,
                lambda st: (st.get("counts") or {}).get("pacs", 0) >= batch_n,
                timeout_sec=25,
                poll_interval=0.45,
            )
            # Hold briefly so the viewer sees the full stack arrive & "3 stored" settle
            sleep_page(page, 2.2)
            seg_start = mark("closeup_xray_pacs", seg_start, speed=1.0)

            # -----------------------------------------------------------------
            # SHOT 3: Close-Up on Apache Airflow + Deck Queue + MedGemma GPU
            # -----------------------------------------------------------------
            set_caption(
                page,
                captions,
                "03",
                "Apache Airflow + Local GPU Queue",
                "Airflow fetches, de-identifies, and queues each exam for local MedGemma 2 E4B",
                position="top",
            )
            page.evaluate(
                "() => window.__openradDirector.focusSelectors(['#node-download','#node-gpu','#node-ai-report'], 1.72, 1100, 0, -20)"
            )
            sleep_page(page, 3.6)
            seg_start = mark("closeup_airflow_gpu_1x", seg_start, speed=1.0)

            set_speed_badge(page, "2.5× GPU")
            wait_for_pipeline_condition(
                page,
                base_url,
                lambda st: (st.get("counts") or {}).get("analyzed", 0) >= 1,
                timeout_sec=50,
            )
            sleep_page(page, 1.2)
            set_speed_badge(page, "")
            seg_start = mark("closeup_gpu_crunch", seg_start, speed=2.5)

            # -----------------------------------------------------------------
            # SHOT 4: Live MedGemma System Prompt Editor Highlight
            # -----------------------------------------------------------------
            page.evaluate("() => window.__openradDirector.resetCamera(850)")
            set_caption(
                page,
                captions,
                "04",
                "Live Editable MedGemma System Prompt",
                "Inspect or customize the reporting and ACR RADPEER prompts without restarting",
            )
            sleep_page(page, 0.95)
            smooth_click(page, "#btn-prompt", pause_before=0.55)
            page.evaluate("() => window.__openradDirector.hideCursor()")
            sleep_page(page, 2.0)
            smooth_click(page, "#tab-radpeer", pause_before=0.5)
            page.evaluate("() => window.__openradDirector.hideCursor()")
            sleep_page(page, 1.6)
            smooth_click(page, "#prompt-modal .modal-foot .modal-btns button:first-child", pause_before=0.45)
            page.evaluate("() => window.__openradDirector.hideCursor()")
            sleep_page(page, 0.5)
            seg_start = mark("prompt_editor", seg_start, speed=1.0)

            # -----------------------------------------------------------------
            # SHOT 5: Backward Pass (STOW-RS) + Convergence + Performance Dock
            # -----------------------------------------------------------------
            set_caption(
                page,
                captions,
                "05",
                "Shadow AI Overlays Saved Back to PACS",
                "AI findings return via STOW-RS and converge with the regular radiologist workflow",
                position="top",
            )
            set_speed_badge(page, "3×")
            wait_for_pipeline_condition(
                page,
                base_url,
                lambda st: (st.get("counts") or {}).get("graded", 0) >= batch_n,
                timeout_sec=120,
            )
            set_speed_badge(page, "")
            seg_start = mark("finish_batch_fast", seg_start, speed=3.0)

            sleep_page(page, 1.4)
            seg_start = mark("completed_wide", seg_start, speed=1.0)

            set_caption(
                page,
                captions,
                "06",
                "Live GPU Performance Telemetry",
                "Real-time inference latency, total turnaround time, throughput, and VRAM usage",
                position="top",
            )
            page.evaluate(
                "() => window.__openradDirector.focusPoint(0.24, 0.95, 1.55, 1000)"
            )
            sleep_page(page, 3.6)
            page.evaluate("() => window.__openradDirector.resetCamera(850)")
            sleep_page(page, 0.95)
            seg_start = mark("closeup_perf_dock", seg_start, speed=1.0)

            # -----------------------------------------------------------------
            # SHOT 6: Quick Peek at Embedded Orthanc PACS
            # -----------------------------------------------------------------
            set_caption(
                page,
                captions,
                "07",
                "Embedded Orthanc PACS Server",
                "All clinical studies, prior exams, and AI overlay series live inside standard DICOM storage",
            )
            smooth_click(page, "#node-pacs a.node-link", pause_before=0.55)
            page.wait_for_load_state("networkidle")
            ensure_director(page)
            set_caption(
                page,
                captions,
                "07",
                "Embedded Orthanc PACS Server",
                "All clinical studies, prior exams, and AI overlay series live inside standard DICOM storage",
            )
            sleep_page(page, 3.2)
            smooth_click(page, "header a.btn", pause_before=0.5)
            page.wait_for_load_state("networkidle")
            ensure_director(page)
            sleep_page(page, 0.6)
            seg_start = mark("orthanc_peek", seg_start, speed=1.0)

            # -----------------------------------------------------------------
            # SHOT 7: Climax — Validation Tool (Live OHIF v3 + ACR RADPEER)
            # -----------------------------------------------------------------
            set_caption(
                page,
                captions,
                "08",
                "Validation Tool — Live OHIF v3 & ACR RADPEER",
                "Review the 16-bit study in OHIF alongside human vs. AI reports and discrepancy tags",
            )
            smooth_click(page, "#node-radpeer a.node-link", pause_before=0.55)
            page.wait_for_load_state("networkidle")
            ensure_director(page)
            set_caption(
                page,
                captions,
                "08",
                "Validation Tool — Live OHIF v3 & ACR RADPEER",
                "Review the 16-bit study in OHIF alongside human vs. AI reports and discrepancy tags",
            )
            # Wait for OHIF v3 iframe to render & dismiss first-run tour/disclaimer popups
            sleep_page(page, 3.5)
            try:
                ohif_frame = page.frame_locator("iframe").first
                for btn_txt in ("Skip all", "Confirm and hide"):
                    loc = ohif_frame.get_by_text(btn_txt, exact=False).first
                    if loc.is_visible(timeout=1500):
                        loc.click(timeout=1500)
                        sleep_page(page, 0.25)
            except Exception:
                pass
            # Start clean Validation Tool clip right after OHIF overlays are dismissed
            seg_start = rec.now()
            sleep_page(page, 2.8)
            seg_start = mark("validation_ohif_wide", seg_start, speed=1.0)

            page.evaluate("() => window.__openradDirector.hideCursor()")
            page.evaluate(
                "() => window.__openradDirector.focusPoint(0.58, 0.44, 1.32, 1150)"
            )
            sleep_page(page, 3.6)
            page.evaluate("() => window.__openradDirector.resetCamera(950)")
            sleep_page(page, 1.3)
            seg_start = mark("validation_ohif_closeup", seg_start, speed=1.0)

            total_end_ts = rec.stop()
            context.close()
            browser.close()

        print(f"[Director] Captured {len(rec.frames)} screencast frames over {total_end_ts:.1f}s")
        build_final_video(rec.frames, total_end_ts, segments, out_mp4, out_gif, args.width, args.height)
        size_mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"\n[Done] Highlight video ready: {out_mp4} ({size_mb:.2f} MB)")
        if out_gif and out_gif.exists():
            gif_mb = out_gif.stat().st_size / (1024 * 1024)
            print(f"[Done] README GIF ready:      {out_gif} ({gif_mb:.2f} MB)")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if orig_thinking != args.thinking:
            try:
                api_json(
                    f"{base_url}/api/inference/config",
                    method="POST",
                    payload={"enable_thinking": orig_thinking},
                )
                print(f"[Director] Restored thinking_enabled={orig_thinking}")
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
