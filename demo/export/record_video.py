# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright>=1.50"]
# ///
"""Exporte la démo en vidéo, image par image, avec son et musique.

La page est ouverte avec ``?record`` (web/src/record.ts) : elle ne tourne plus en temps réel, chaque
image avance le temps d'exactement 1/fps, quel que soit son temps de rendu. Le script capture chaque image
(HUD compris) et la passe à ffmpeg ; le son (moteur, musique) est calculé hors ligne par la page en même
temps, puis récupéré en WAV et assemblé avec l'image.

Prérequis : le visualiseur servi (``npm run dev`` ou ``npm run preview``), Google Chrome, ffmpeg.

    uv run demo/export/record_video.py --url http://localhost:5173/ --out demo.mp4
    uv run demo/export/record_video.py --from 40 --to 60 --out essai.mp4   # un extrait (heures du spectacle)
"""

from __future__ import annotations

import argparse
import base64
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright

CHUNK = 4 << 20  # octets du WAV par aller-retour
FADE_OUT = 3.0  # s : le spectacle finit par un fondu au noir, le son suit


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:5173/", help="adresse du visualiseur")
    p.add_argument("--out", type=Path, default=Path("demo.mp4"))
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument(
        "--scale",
        type=float,
        default=2,
        help="rendu à N fois la définition, réduit à la capture",
    )
    p.add_argument("--from", dest="start", type=float, default=0.0, help="début (s, heure du spectacle)")
    p.add_argument("--to", dest="end", type=float, default=None, help="fin (s) ; par défaut la fin")
    p.add_argument("--crf", type=int, default=16, help="qualité x264 (plus bas : meilleur)")
    p.add_argument("--png", action="store_true", help="captures PNG sans perte (7 fois plus lent)")
    p.add_argument("--headed", action="store_true", help="fenêtre visible (si pas de GPU sans fenêtre)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    query = urlencode({"record": "", "fps": args.fps, **({"t": args.start} if args.start > 0 else {})})
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            channel="chrome",
            headless=not args.headed,
            args=[
                "--use-angle=metal",
                "--enable-gpu",
                "--ignore-gpu-blocklist",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        page = browser.new_page(
            viewport={"width": args.width, "height": args.height}, device_scale_factor=args.scale
        )
        page.on("console", lambda m: m.type == "error" and print(f"[page] {m.text}", file=sys.stderr))
        page.goto(f"{args.url}?{query}")
        page.wait_for_function("window.demoRecord", timeout=120_000)
        gpu = page.evaluate(
            """() => { const gl = document.createElement('canvas').getContext('webgl2');
                       const i = gl.getExtension('WEBGL_debug_renderer_info');
                       return i ? gl.getParameter(i.UNMASKED_RENDERER_WEBGL) : '?'; }"""
        )
        duration = page.evaluate("demoRecord.duration")
        end = min(args.end if args.end is not None else duration, duration)
        frames = round((end - args.start) * args.fps)
        print(f"GPU : {gpu}")
        print(f"{frames} images ({args.start:.1f} → {end:.1f} s, {args.fps} i/s, {args.width}×{args.height})")

        video = Path(tmp) / "video.mp4"
        encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "image2pipe",
                "-framerate",
                str(args.fps),
                "-c:v",
                "png" if args.png else "mjpeg",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                str(args.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(video),
            ],
            stdin=subprocess.PIPE,
        )
        assert encoder.stdin is not None
        shot = {"type": "png"} if args.png else {"type": "jpeg", "quality": 95}
        began = time.monotonic()
        for i in range(frames):
            page.evaluate("demoRecord.step()")
            encoder.stdin.write(page.screenshot(scale="css", **shot))
            if (i + 1) % (args.fps * 2) == 0 or i + 1 == frames:
                elapsed = time.monotonic() - began
                eta = elapsed / (i + 1) * (frames - i - 1)
                print(
                    f"  {i + 1}/{frames} · {elapsed / (i + 1):.2f} s/image · reste {eta / 60:.0f} min",
                    flush=True,
                )
        encoder.stdin.close()
        if encoder.wait() != 0:
            sys.exit("ffmpeg a échoué sur l'image")

        fade = FADE_OUT if end >= duration - 1e-3 else 0.0
        size = page.evaluate(f"demoRecord.finish({frames / args.fps}, {fade})")
        audio = Path(tmp) / "audio.wav"
        with audio.open("wb") as f:
            for start in range(0, size, CHUNK):
                f.write(base64.b64decode(page.evaluate(f"demoRecord.chunk({start}, {CHUNK})")))
        browser.close()

        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-i",
                str(audio),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(args.out),
            ],
            check=True,
        )
    print(f"→ {args.out} ({args.out.stat().st_size / 1e6:.0f} Mo)")


if __name__ == "__main__":
    main()
