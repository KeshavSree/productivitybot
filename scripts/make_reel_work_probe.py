"""Create the blind audiovisual pairing clip using macOS speech and ffmpeg."""

import json
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    number = str(10000 + secrets.randbelow(90000))
    words = [
        "pebble",
        "cactus",
        "ribbon",
        "turtle",
        "velvet",
        "lantern",
        "button",
        "pencil",
        "maple",
        "basket",
        "sunset",
        "garden",
        "marble",
        "jacket",
    ]
    sound = " ".join(secrets.SystemRandom().sample(words, 2))
    segments = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
    boxes = dict(
        a=(7, 0, 36, 7),
        b=(43, 7, 7, 37),
        c=(43, 51, 7, 37),
        d=(7, 88, 36, 7),
        e=(0, 51, 7, 37),
        f=(0, 7, 7, 37),
        g=(7, 44, 36, 7),
    )
    filters = []
    for i, digit in enumerate(number):
        for segment in segments[int(digit)]:
            x, y, w, h = boxes[segment]
            filters.append(
                f"drawbox=x={x+160+68*i}:y={y+125}:w={w}:h={h}:color=white:t=fill:enable='between(t,3,5)'"
            )
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "voice.aiff"
        subprocess.run(["say", "-o", str(audio), "The spoken words are " + sound], check=True, timeout=45)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=navy:s=640x360:r=24:d=12",
                "-i",
                str(audio),
                "-vf",
                ",".join(filters),
                "-af",
                "adelay=7500:all=1",
                "-t",
                "12",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                "-map_metadata",
                "-1",
                str(directory / "0.mp4"),
            ],
            check=True,
            timeout=45,
        )
    (directory / "probe.json").write_text(json.dumps({"visual": number, "sound": sound}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
