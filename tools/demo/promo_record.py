#!/usr/bin/env python3
"""Render tools/demo/promo.html into the promo video, with or without its narration.

promo_script.json is the storyboard: when each scene runs, its title and what
the narrator says in it. promo_trace.json (trace.py --promo) is the typing.

  no option         build/promo/zhiyin-<version>-promo-silent.mp4, without sound
  --audio-dir DIR   build/promo/zhiyin-<version>-promo.mp4 with the narration:
                    DIR/<scene id>.wav or .mp3 for each scene. The silence
                    around a clip is cut and all are brought to one loudness.
                    A scene whose clip runs longer than it does waits for it,
                    and the scenes after it start later.
  --key-sounds      a soft tick for each key press, in the same file, with the
                    narration or on its own

Usage (needs what record.py needs):
  uv run --no-project --with playwright python tools/demo/promo_record.py [--audio-dir DIR] [--key-sounds] [--out FILE]
"""

import argparse
import array
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import wave

import record

PAGE_SIZE = (1920, 1080)  # promo.html's stage, in CSS pixels
PAGE_SCALE = 2            # drawn at twice the video's size: smooth edges and slow moves
JOBS = 7                  # Chrome processes that share the frames
FPS = 30
RATE = 48000              # of all the sound
LOUDNESS = -16            # of each narration clip, in LUFS
KEY_LEVEL = 0.05          # a key's peak, of full scale: well under a voice
TAIL_MS = 300             # after a clip, before the next scene
SILENCE = "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.04"
TRIM = f"{SILENCE},areverse,{SILENCE},areverse"


def load_script():
    """The storyboard, checked: scenes back to back, and the text for speech
    synthesis the same as the lines, tags aside."""
    with open(os.path.join(record.HERE, "promo_script.json"), encoding="utf-8") as f:
        script = json.load(f)
    clock = 0
    for scene in script["scenes"]:
        if scene["start_ms"] != clock:
            raise SystemExit(f"{scene['id']} starts at {scene['start_ms']} ms, the scene before it ends at {clock} ms")
        clock = scene["end_ms"]
        voice = scene["voice"]
        spoken = re.sub(r"<[^>]*>|\s", "", voice["tts_text"])
        if spoken != re.sub(r"\s", "", "".join(line["text"] for line in voice["lines"])):
            raise SystemExit(f"{scene['id']}: tts_text and lines do not say the same")
    return script


def find_clips(script, audio_dir):
    """{scene id: its narration clip}, for the scenes that have one."""
    clips, missing = {}, []
    for scene in script["scenes"]:
        paths = [os.path.join(audio_dir, scene["id"] + ending) for ending in (".wav", ".mp3")]
        found = [path for path in paths if os.path.isfile(path)]
        if found:
            clips[scene["id"]] = found[0]
        else:
            missing.append(scene["id"])
    if not clips:
        raise SystemExit(f"no narration in {audio_dir}: expected {missing[0]}.wav or {missing[0]}.mp3, and so on")
    if missing:
        print(f"without narration: {', '.join(missing)}")
    return clips


def prepare_clip(source, out):
    """Write `source` as `out` without the silence around it, at LOUDNESS;
    returns its length in ms."""
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", source, "-af", f"{TRIM},loudnorm=print_format=json",
                          "-f", "null", "-"], check=True, capture_output=True, text=True).stderr
    loudness = float(json.loads(log[log.rindex("{"):log.rindex("}") + 1])["input_i"])
    if math.isinf(loudness):
        raise SystemExit(f"{source} is silent")
    record.ffmpeg("-i", source, "-af", f"{TRIM},volume={LOUDNESS - loudness:.2f}dB", "-ar", RATE, "-ac", 1, out)
    with wave.open(out) as clip:
        return math.ceil(clip.getnframes() * 1000 / RATE)


def make_room(script, lengths):
    """Lengthen each scene whose clip would run past its end, `lengths` being
    {scene id: ms}, and move the scenes after it."""
    clock = 0
    for scene in script["scenes"]:
        planned = scene["end_ms"] - scene["start_ms"]
        needed = scene["voice"]["starts_after_ms"] + lengths[scene["id"]] + TAIL_MS if scene["id"] in lengths else 0
        if needed > planned:
            print(f"{scene['id']}: {needed - planned} ms longer for its clip")
        scene["start_ms"] = clock
        clock = scene["end_ms"] = clock + max(planned, needed)


def key_sound(kind, chance):
    """One key press, as samples from -1 to 1: a click over a low knock, a
    little different each time."""
    pitch, click_ms, level = {"key": (210, 5, 0.8), "space": (140, 8, 0.9), "return": (165, 9, 1.0)}[kind]
    pitch *= chance.uniform(0.94, 1.06)
    level *= chance.uniform(0.85, 1.0)
    samples, dull = [], 0.0
    for i in range(RATE * 70 // 1000):
        ms = i * 1000 / RATE
        dull += 0.35 * (chance.uniform(-1, 1) - dull)  # noise without its hiss
        click = dull * math.exp(-ms / click_ms)
        knock = math.sin(2 * math.pi * pitch * ms / 1000) * math.exp(-ms / 13)
        samples.append(level * min(1, ms) * (0.9 * click + 0.45 * knock))
    return samples


def write_key_sounds(presses, duration, out):
    """A track of `duration` ms with a sound at each of `presses`, promo.html's
    [{"at": ms, "sound": kind}, ...]."""
    chance = random.Random(7)  # the same track every time
    track = [0.0] * (duration * RATE // 1000)
    for press in presses:
        start = round(press["at"] * RATE / 1000)
        for i, sample in enumerate(key_sound(press["sound"], chance)):
            if start + i < len(track):
                track[start + i] += sample
    peak = max(1e-9, max(abs(sample) for sample in track))
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(array.array("h", (round(32767 * KEY_LEVEL * sample / peak) for sample in track)).tobytes())


def encode(frames, sounds, duration, out):
    """Encode the frames with `sounds`, [(path, ms at which it starts), ...]."""
    inputs = [arg for path, _ in sounds for arg in ("-i", path)]
    audio = []
    if sounds:
        placed = [f"[{i}:a]adelay={at}:all=1[s{i}]" for i, (_, at) in enumerate(sounds, 1)]
        labels = "".join(f"[s{i}]" for i in range(1, len(sounds) + 1))
        mix = f"{labels}amix=inputs={len(sounds)}:normalize=0,alimiter=limit=0.89:level=0,apad[mix]"
        audio = ["-filter_complex", ";".join([*placed, mix]), "-map", "0:v", "-map", "[mix]",
                 "-c:a", "aac", "-b:a", "192k", "-ar", RATE, "-ac", 2]
    # aq-mode 3 spends more bits on the dark, where the backdrop's soft light
    # would show as bands.
    record.ffmpeg(*frames, *inputs, *audio, "-vf", "format=yuv420p", *record.BT709, "-c:v", "libx264",
                  "-preset", "slow", "-crf", 16, "-x264-params", "aq-mode=3", "-t", duration / 1000,
                  "-movflags", "+faststart", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", help="narration clips, one per scene")
    ap.add_argument("--key-sounds", action="store_true", help="a soft tick for each key press")
    ap.add_argument("--out", help="write the video here instead")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")
    script = load_script()
    with open(os.path.join(record.HERE, "promo_trace.json"), encoding="utf-8") as f:
        trace = json.load(f)
    ending = "" if args.audio_dir or args.key_sounds else "-silent"
    out = args.out or os.path.join(record.ROOT, "build", "promo", f"zhiyin-{trace['version']}-promo{ending}.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="zhiyin_promo_") as folder:
        clips = {}
        if args.audio_dir:
            for scene_id, source in find_clips(script, args.audio_dir).items():
                clip = os.path.join(folder, scene_id + ".wav")
                clips[scene_id] = (clip, prepare_clip(source, clip))
            make_room(script, {scene_id: length for scene_id, (_, length) in clips.items()})
        video, frames = record.render("promo.html", {"script": script, "trace": trace}, folder, FPS, PAGE_SIZE,
                                      PAGE_SCALE, JOBS)
        sounds = [(clips[scene["id"]][0], scene["start_ms"] + scene["voice"]["starts_after_ms"])
                  for scene in script["scenes"] if scene["id"] in clips]
        if args.key_sounds:
            ticks = os.path.join(folder, "keys.wav")
            write_key_sounds(video["keys"], video["duration"], ticks)
            sounds.append((ticks, 0))
        encode(frames, sounds, video["duration"], out)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB, {video['duration'] / 1000:.1f} s)")


if __name__ == "__main__":
    main()
