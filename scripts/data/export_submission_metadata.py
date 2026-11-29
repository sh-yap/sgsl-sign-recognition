"""Export aggregate submission metadata without participant-level records.

The private input manifest is never copied. The output schema is deliberately
small and contains no signer identifiers, recording identifiers, paths, names,
timestamps, locations, or row-level sample records.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


REQUIRED_COLUMNS = {"signer", "recording", "label", "variant", "view"}
ALLOWED_VIEWS = ("front", "left", "right")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/processed/manifest.csv"),
        help="Private processed manifest (never copied to the output).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/dataset"),
        help="Directory for aggregate, submission-safe outputs.",
    )
    parser.add_argument(
        "--minimum-group-size",
        type=int,
        default=5,
        help="Refuse to publish a class with fewer source recordings.",
    )
    return parser.parse_args()


def read_private_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = REQUIRED_COLUMNS.difference(columns)
        if missing:
            raise ValueError(f"Private manifest is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Private manifest is empty")
    return rows, columns


def normalise(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    signer = row["signer"].strip()
    recording = row["recording"].strip()
    label = row["label"].strip().lower().replace(" ", "_")
    variant = row["variant"].strip().lower()
    view = row["view"].strip().lower()
    if not signer or not recording or not label:
        raise ValueError("Signer, recording, and label must be non-empty privately")
    if view not in ALLOWED_VIEWS:
        raise ValueError(f"Unexpected view {view!r}")
    return signer, recording, label, variant, view


def aggregate(rows: list[dict[str, str]], minimum_group_size: int) -> tuple[dict, list[dict]]:
    participants: set[str] = set()
    recordings: set[tuple[str, str]] = set()
    views = Counter()
    by_label: dict[str, dict] = defaultdict(
        lambda: {
            "recordings": set(),
            "clips": 0,
            "views": Counter(),
            "variants": set(),
        }
    )

    seen_clips: set[tuple[str, str, str]] = set()
    for row in rows:
        signer, recording, label, variant, view = normalise(row)
        participant_recording = (signer, recording)
        clip_key = (signer, recording, view)
        if clip_key in seen_clips:
            raise ValueError(f"Duplicate private clip for recording/view: {clip_key}")
        seen_clips.add(clip_key)
        participants.add(signer)
        recordings.add(participant_recording)
        views[view] += 1
        group = by_label[label]
        group["recordings"].add(participant_recording)
        group["clips"] += 1
        group["views"][view] += 1
        group["variants"].add(variant or "default")

    if set(views) != set(ALLOWED_VIEWS):
        raise ValueError(f"Expected views {ALLOWED_VIEWS}, got {sorted(views)}")

    distribution = []
    for label in sorted(by_label):
        group = by_label[label]
        source_count = len(group["recordings"])
        if source_count < minimum_group_size:
            raise ValueError(
                f"Refusing to publish {label!r}: {source_count} source recordings "
                f"is below the minimum group size {minimum_group_size}"
            )
        distribution.append(
            {
                "label": label,
                "source_recordings": source_count,
                "processed_view_clips": group["clips"],
                "front_clips": group["views"]["front"],
                "left_clips": group["views"]["left"],
                "right_clips": group["views"]["right"],
                "variant_count": len(group["variants"]),
            }
        )

    summary = {
        "artifact": "submission-safe aggregate dataset metadata",
        "version": 1,
        "dataset_name": "team-collected SgSL multi-view dataset",
        "language": "Singapore Sign Language",
        "collection_support": "SIT Sign Language Club",
        "collection_method": (
            "Volunteer signers recorded a project-supplied list of prompted "
            "target words using the project recording protocol."
        ),
        "counts": {
            "volunteer_signers": len(participants),
            "semantic_classes": len(by_label),
            "source_recordings": len(recordings),
            "views_per_source_recording": len(ALLOWED_VIEWS),
            "processed_view_clips": len(rows),
        },
        "views": list(ALLOWED_VIEWS),
        "annotations": [
            "prompted sign/gloss",
            "recording variant",
            "camera view",
        ],
        "public_release": {
            "raw_media_included": False,
            "processed_media_included": False,
            "participant_identifiers_included": False,
            "row_level_manifest_included": False,
            "absolute_paths_included": False,
        },
    }
    return summary, distribution


def write_outputs(
    manifest: Path, output_dir: Path, summary: dict, distribution: list[dict]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary["private_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()

    summary_path = output_dir / "public_dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    distribution_path = output_dir / "public_class_distribution.csv"
    with distribution_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(distribution[0]))
        writer.writeheader()
        writer.writerows(distribution)

    print(f"Wrote aggregate summary: {summary_path}")
    print(f"Wrote aggregate class distribution: {distribution_path}")
    print("No participant identifiers or row-level records were exported.")


def main() -> int:
    args = arguments()
    if args.minimum_group_size < 2:
        raise ValueError("Minimum group size must be at least 2")
    manifest = args.manifest.resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Private manifest does not exist: {manifest}")
    rows, _ = read_private_manifest(manifest)
    summary, distribution = aggregate(rows, args.minimum_group_size)
    write_outputs(manifest, args.output_dir, summary, distribution)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
