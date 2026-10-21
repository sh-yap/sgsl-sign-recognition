"""Split sequential front/left/right recordings into normalized MP4 clips."""

import argparse
import csv
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import av

EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm"}
VIEWS = ("front", "left", "right")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("dataset/processed"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def label_and_variant(recording):
    name = recording.strip().lower().replace(" ", "_")
    if name in {"full_v1", "full_v2"}:
        return "full", name[-2:]
    return name, ""


def duration_seconds(container, stream):
    if stream.duration is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return float(container.duration / av.time_base)
    raise ValueError("video has no usable duration metadata")


def output_stream(container, args):
    stream = container.add_stream("libx264", rate=args.fps)
    stream.width = args.width
    stream.height = args.height
    stream.pix_fmt = "yuv420p"
    stream.options = {
        "crf": str(args.crf),
        "preset": args.preset,
        "g": str(args.fps * 2),
    }
    return stream


def manifest_rows(source, paths, duration, stream, args, status):
    signer = source.parents[1].name
    recording = source.parent.name
    label, variant = label_and_variant(recording)
    source_fps = float(stream.average_rate) if stream.average_rate else None
    section = duration / 3
    rows = []
    for index, (view, path) in enumerate(zip(VIEWS, paths, strict=True)):
        rows.append(
            {
                "signer": signer,
                "recording": recording,
                "label": label,
                "variant": variant,
                "view": view,
                "source_path": source.as_posix(),
                "source_extension": source.suffix.lower(),
                "source_codec": stream.codec_context.name,
                "source_width": stream.width,
                "source_height": stream.height,
                "source_fps": f"{source_fps:.6f}" if source_fps else "",
                "source_duration_seconds": f"{duration:.6f}",
                "segment_start_seconds": f"{index * section:.6f}",
                "segment_end_seconds": f"{(index + 1) * section:.6f}",
                "output_path": path.as_posix(),
                "output_width": args.width,
                "output_height": args.height,
                "output_fps": args.fps,
                "status": status,
            }
        )
    return rows


def split_video(source, output_root, args):
    signer = source.parents[1].name
    recording = source.parent.name
    destination = output_root / signer / recording
    destination.mkdir(parents=True, exist_ok=True)
    finals = [destination / f"{view}.mp4" for view in VIEWS]

    if not args.force and all(path.exists() and path.stat().st_size for path in finals):
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            duration = duration_seconds(container, stream)
            return manifest_rows(source, finals, duration, stream, args, "existing")

    partials = [path.with_suffix(".partial.mp4") for path in finals]
    for path in partials:
        path.unlink(missing_ok=True)

    source_container = av.open(str(source))
    destinations = []
    try:
        source_stream = source_container.streams.video[0]
        duration = duration_seconds(source_container, source_stream)
        section_duration = duration / 3
        start_time = (
            float(source_stream.start_time * source_stream.time_base)
            if source_stream.start_time is not None
            else 0.0
        )
        streams = []
        for path in partials:
            container = av.open(
                str(path), mode="w", options={"movflags": "+faststart"}
            )
            destinations.append(container)
            streams.append(output_stream(container, args))

        counts = [0, 0, 0]
        next_times = [0.0, 0.0, 0.0]
        interval = 1.0 / args.fps
        for frame in source_container.decode(source_stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * frame.time_base) - start_time
            if timestamp < 0:
                continue
            section = min(int(timestamp / section_duration), 2)
            local_time = timestamp - section * section_duration
            if local_time + 1e-6 < next_times[section]:
                continue

            converted = frame.reformat(
                width=args.width, height=args.height, format="yuv420p"
            )
            converted.pts = counts[section]
            converted.time_base = Fraction(1, args.fps)
            for packet in streams[section].encode(converted):
                destinations[section].mux(packet)
            counts[section] += 1
            next_times[section] += interval

        for container, stream in zip(destinations, streams, strict=True):
            for packet in stream.encode():
                container.mux(packet)
        if any(count == 0 for count in counts):
            raise RuntimeError("one or more output views contain no frames")
        for container in destinations:
            container.close()
        destinations.clear()
        for partial, final in zip(partials, finals, strict=True):
            os.replace(partial, final)
        return manifest_rows(
            source, finals, duration, source_stream, args, "created"
        )
    finally:
        source_container.close()
        for container in destinations:
            container.close()


def write_manifest(output_root, rows):
    final = output_root / "manifest.csv"
    partial = final.with_suffix(".partial.csv")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, final)
    return final


def main():
    args = arguments()
    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    if not raw_root.is_dir():
        print(f"Raw dataset directory does not exist: {raw_root}", file=sys.stderr)
        return 2

    sources = sorted(
        path
        for path in raw_root.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )
    invalid = [path for path in sources if len(path.relative_to(raw_root).parts) != 3]
    if invalid:
        print(f"Unexpected raw video location: {invalid[0]}", file=sys.stderr)
        return 2
    if args.limit is not None:
        sources = sources[:args.limit]
    if not sources:
        print(f"No supported videos found below: {raw_root}", file=sys.stderr)
        return 2

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(sources)} source recording(s).")
    started = time.monotonic()
    rows = []
    failures = []
    for index, source in enumerate(sources, start=1):
        item_started = time.monotonic()
        print(
            f"[{index:03d}/{len(sources):03d}] "
            f"{source.parents[1].name}/{source.parent.name}/{source.name}",
            flush=True,
        )
        try:
            rows.extend(split_video(source, output_root, args))
            print(f"    completed in {time.monotonic() - item_started:.1f}s", flush=True)
        except Exception as exc:
            failures.append((source, str(exc)))
            print(f"    FAILED: {exc}", file=sys.stderr, flush=True)

    if rows:
        print(f"Manifest: {write_manifest(output_root, rows)}")
    print(
        f"Finished in {(time.monotonic() - started) / 60:.1f} minutes: "
        f"{len(rows)} clip record(s), {len(failures)} failed source(s)."
    )
    for path, error in failures:
        print(f"FAILED\t{path}\t{error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
