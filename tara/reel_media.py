"""Prepare a complete guest-playable Reel for ChatGPT Work."""

import asyncio
import json
import math
import os
import re
import signal
from pathlib import Path


from .reels import find_reel


async def command(*args, cwd, timeout=90, probe=False):
    env = {
        "HOME": str(cwd),
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=cwd,
        env=env,
        start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE if probe else asyncio.subprocess.DEVNULL,
    )
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout)
        if probe:
            # ffmpeg prints local media duration and exits without an output file.
            match = re.search(rb"Duration: (\d+):(\d+):([\d.]+)", stderr)
            if not match:
                raise ValueError("Missing video duration")
            return int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
        if proc.returncode:
            raise RuntimeError(f"{Path(args[0]).name} failed")
    finally:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()


async def extract(url, directory, downloader, ffmpeg):
    reel = find_reel(url)
    if not reel or reel.url != url:
        raise ValueError("Expected a canonical Reel URL")
    # Separate video and audio streams need no merger and can share one guest metadata request.
    await command(
        downloader,
        "--ignore-config",
        "--no-cache-dir",
        "--no-playlist",
        "--quiet",
        "--no-progress",
        "--socket-timeout",
        "12",
        "--retries",
        "1",
        "--max-filesize",
        "24M",
        "--match-filter",
        "duration <=? 240",
        "--write-info-json",
        "-f",
        "worstvideo/worst,bestaudio/best/worstvideo",
        "-o",
        "%(format_id)s.%(ext)s",
        "--",
        url,
        cwd=directory,
    )
    meta_file = next(iter(directory.glob("*.info.json")), None)
    if not meta_file:
        raise ValueError("No playable Reel within the duration limit")
    info = json.loads(meta_file.read_text())
    files = {p.name: p for p in directory.iterdir() if p.suffix in {".mp4", ".m4a", ".webm", ".mov"}}
    video = audio = None
    for fmt in info.get("formats", []):
        path = files.get(f"{fmt.get('format_id')}.{fmt.get('ext')}")
        if path and 0 < path.stat().st_size <= 25 * 1024 * 1024:
            if fmt.get("vcodec") != "none":
                video = path
            if fmt.get("acodec") != "none":
                audio = path
    if not video:
        raise ValueError("No usable video stream")
    base = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
    ]
    duration = await command(
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(video),
        cwd=directory,
        probe=True,
    )
    if not math.isfinite(duration) or duration < 0 or duration > 240:
        raise ValueError("Unsupported duration")
    # Keep the entire timeline and combine separately delivered Instagram streams.
    # H.264/AAC with fast-start is playable by browsers even when the guest stream is VP9.
    inputs = [*base, "-i", str(video)]
    if audio and audio != video:
        inputs += ["-protocol_whitelist", "file,pipe", "-i", str(audio)]
    tracks = ["-map", "0:v:0"]
    if audio:
        tracks += ["-map", ("0" if audio == video else "1") + ":a:0"]
    output = directory / "reel.mp4"
    await command(
        *inputs,
        *tracks,
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "25",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "80k",
        "-movflags",
        "+faststart",
        str(output),
        cwd=directory,
        timeout=240,
    )
    if not 0 < output.stat().st_size <= 48 * 1024 * 1024:
        raise ValueError("Unsupported MP4 size")
    return output
