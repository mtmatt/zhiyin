#!/usr/bin/env python3
"""Render tools/demo/demo.html frame by frame into docs/demo.mp4 and docs/demo.gif.

The page is driven by its own timeline (renderAt), one screenshot per frame,
so the video is smooth however long a screenshot takes, and several Chrome
processes can share the frames. Needs Google Chrome (Playwright drives it
headless, with a throwaway profile) and ffmpeg. promo_record.py renders the
promo video with the functions here.

Usage (Playwright is not one of the project's dependencies):
  uv run --no-project --with playwright python tools/demo/record.py [--trace FILE] [--fps 30] [--out-dir docs]
"""

import argparse
import base64
import functools
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PAGE_SIZE = (1280, 720)  # demo.html's stage, in CSS pixels
PAGE_SCALE = 1.5         # device pixels per CSS pixel: the video's size, exactly
VIDEO_SIZE = (1920, 1080)
GIF_WIDTH, GIF_FPS = 960, 15
JOBS = 4                 # Chrome processes that share the frames
# The frames are sRGB. Unless told, ffmpeg turns them into YUV with SD video's
# matrix (BT.601), and players that expect HD's show the colors shifted.
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def ffmpeg_command(*args):
    return ["ffmpeg", "-loglevel", "error", "-y", *map(str, args)]


def ffmpeg(*args):
    subprocess.run(ffmpeg_command(*args), check=True)


def frame_count(video, fps):
    return round(video["duration"] * fps / 1000)


def part_path(folder, job):
    return os.path.join(folder, f"part{job}.mp4")


def render_part(job, jobs, html, data, folder, fps, page_size, page_scale):
    """Draw the `job`th of `jobs` equal runs of frames into part_path, at the
    video's size and pixel for pixel; returns what the page's setup returned."""
    from playwright.sync_api import sync_playwright

    width, height = page_size
    # Several times faster than page.screenshot, with the same pixels.
    shot = {"format": "png", "optimizeForSpeed": True,
            "clip": {"x": 0, "y": 0, "width": width, "height": height, "scale": page_scale}}
    # A page drawn larger than the video has shades between two of its pixels.
    # 10 bits keep them, and encoding to 8 bits then dithers them; a page drawn
    # at the video's size has none, and its flat colors would only get speckles.
    pixels = "yuv444p10le" if width * page_scale > VIDEO_SIZE[0] else "yuv444p"
    scale = f"scale={VIDEO_SIZE[0]}:{VIDEO_SIZE[1]}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format={pixels}"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=page_scale)
        page.add_init_script("window.RECORDING = true;")
        page.goto("file://" + os.path.join(HERE, html))
        page.wait_for_function("document.fonts.status === 'loaded' && [...document.images].every(i => i.naturalWidth)")
        video = page.evaluate("data => window.setup(data)", data)
        devtools = page.context.new_cdp_session(page)
        frames = frame_count(video, fps)
        part = subprocess.Popen(
            ffmpeg_command("-f", "image2pipe", "-c:v", "png", "-framerate", fps, "-i", "-", "-vf", scale, *BT709,
                           "-c:v", "libx264", "-preset", "ultrafast", "-qp", 0, part_path(folder, job)),
            stdin=subprocess.PIPE)
        for i in range(frames * job // jobs, frames * (job + 1) // jobs):
            page.evaluate("ms => window.renderAt(ms)", i * 1000 / fps)
            part.stdin.write(base64.b64decode(devtools.send("Page.captureScreenshot", shot)["data"]))
        part.stdin.close()
        if part.wait():
            raise RuntimeError(f"ffmpeg failed on {part_path(folder, job)}")
        browser.close()
    return video


def render(html, data, folder, fps, page_size, page_scale, jobs=JOBS):
    """Every frame of `html`, a page beside this script, drawn into `folder`.
    Returns what its setup(data) returned, {"duration": ms, ...}, and the
    ffmpeg arguments that read the frames back."""
    draw = functools.partial(render_part, jobs=jobs, html=html, data=data, folder=folder, fps=fps,
                             page_size=page_size, page_scale=page_scale)
    with ProcessPoolExecutor(jobs) as pool:
        video = list(pool.map(draw, range(jobs)))[0]
    parts = os.path.join(folder, "parts.txt")
    with open(parts, "w", encoding="utf-8") as f:
        f.writelines(f"file '{part_path(folder, job)}'\n" for job in range(jobs))
    return video, ["-f", "concat", "-safe", 0, "-i", parts]


def encode(frames, mp4, gif):
    ffmpeg(*frames, "-vf", "format=yuv420p", *BT709, "-c:v", "libx264", "-preset", "slow", "-crf", 20,
           "-movflags", "+faststart", mp4)
    # One palette for the whole clip keeps the GIF small and its colors steady.
    scale = f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos"
    ffmpeg(*frames, "-filter_complex",
           f"[0:v]{scale},split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];"
           "[b][p]paletteuse=dither=none:diff_mode=rectangle", gif)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", default=os.path.join(HERE, "trace.json"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "docs"))
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")
    with open(args.trace, encoding="utf-8") as f:
        trace = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    mp4 = os.path.join(args.out_dir, "demo.mp4")
    gif = os.path.join(args.out_dir, "demo.gif")
    with tempfile.TemporaryDirectory(prefix="zhiyin_demo_") as folder:
        video, frames = render("demo.html", trace, folder, args.fps, PAGE_SIZE, PAGE_SCALE)
        encode(frames, mp4, gif)
    for path in (mp4, gif):
        print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    print(f"{frame_count(video, args.fps)} frames, {video['duration'] / 1000:.1f} s")


if __name__ == "__main__":
    main()
