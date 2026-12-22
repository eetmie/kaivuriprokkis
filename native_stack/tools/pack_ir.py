"""Pack a session's raw IR streams (episode-*.ready/camN.y8, resumed runs included) into AV1 video, offline, after recording.

    pack_ir.py SESSION [--threads 3]

Writes camN.ir.av1.mkv beside each camN.y8 and keeps the raw file. AV1 (SVT-AV1, CRF 30, preset 10) made
slew-drift-001's IR 170x smaller (7.6 GB -> 44 MB, both cameras in 78 s on the board); AprilTag corners
moved 0.05 px median, 0.57 px worst. Depth stays lossless zstd. Needs PyAV (`pip install av`), whose wheels
bundle the software encoder; the system ffmpeg on the board only has NVENC, which the Orin Nano lacks.
An episode already packed with the right frame count is skipped; a partial or stale video is written again.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from export_episodes import frame_rows
from native_sessions import committed_episodes

SUFFIX = ".ir.av1.mkv"


def frame_size(episode, camera):
    info = next(frame_rows(episode))[camera]
    return info["height"], info["width"]


def frame_rate(episode):
    session = episode.parent / "session.json"   # bare episode folders have none
    return json.loads(session.read_text())["fps"] if session.exists() else 30


def packed_frames(path):
    import av

    try:
        with av.open(str(path)) as video:
            return sum(1 for packet in video.demux(video=0) if packet.size)
    except (av.error.FFmpegError, OSError):
        return -1


def pack(raw_path, size, fps, threads):
    import av

    raw = np.memmap(raw_path, np.uint8, "r").reshape(-1, *size)
    out_path = raw_path.with_suffix(SUFFIX)
    if out_path.exists() and packed_frames(out_path) == len(raw):
        return f"{out_path}: already packed"
    tmp = out_path.with_name(out_path.name + ".part")
    with av.open(str(tmp), "w", format="matroska") as out:
        stream = out.add_stream("libsvtav1", rate=fps)
        stream.height, stream.width = size
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "30", "preset": "10", "svtav1-params": f"lp={threads}"}
        for frame in raw:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="gray")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    count = packed_frames(tmp)
    if count != len(raw):
        tmp.unlink()
        raise RuntimeError(f"{raw_path}: video has {count} frames, raw has {len(raw)}")
    tmp.replace(out_path)
    return f"{out_path}: {len(raw)} frames, {raw.nbytes / out_path.stat().st_size:.0f}x smaller"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--threads", type=int, default=3, help="encoder threads per camera (cameras run in parallel)")
    args = parser.parse_args()
    jobs = [(raw, frame_size(raw.parent, raw.stem), frame_rate(raw.parent))
            for episode in committed_episodes(args.session) for raw in sorted(episode.glob("cam*.y8"))]
    if not jobs:
        parser.error(f"no episode-*.ready/cam*.y8 in {args.session}")
    with ThreadPoolExecutor(2) as pool:
        for line in pool.map(lambda job: pack(*job, args.threads), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
