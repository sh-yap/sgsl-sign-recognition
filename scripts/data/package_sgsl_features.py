#!/usr/bin/env python3
"""Create a sanitized, hash-recorded V2 feature bundle for private sharing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK = ROOT / "dataset" / "features" / "sgsl_adaptation_v2_stride1_posefull"
DEFAULT_OUTPUT = ROOT / "artifacts" / "packages" / "sgsl_adaptation_v2_stride1_posefull.zip"
PRIVATE_SOURCE = "PRIVATE_SOURCE_VIDEO_NOT_INCLUDED"
REQUIRED_DIRECTORIES = ("landmarks", "active_landmarks", "models")
SAFE_JSON_FILES = (
    "feature_config.json",
    "feature_validation.json",
    "preparation_report.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"Cannot package empty CSV: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sanitize_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    sanitized = []
    for source in rows:
        row = dict(source)
        variant = row.get("variant") or "default"
        cache = Path("landmarks") / row["signer"] / row["label"] / variant / f"{row['view']}.npz"
        for key in ("landmark_file_full", "landmark_file_bbox20", "feature_cache"):
            row[key] = cache.as_posix()
        for key in ("source_path", "output_path"):
            if key in row:
                row[key] = PRIVATE_SOURCE
        sanitized.append(row)
    return sanitized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.resolve()
    output = args.output.resolve()
    if output.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite {output}; use --force")
    for name in REQUIRED_DIRECTORIES:
        if not (work_dir / name).is_dir():
            raise FileNotFoundError(work_dir / name)
    for name in ("derived_manifest.csv", "loso_splits.csv", "dataset_fingerprint.json"):
        if not (work_dir / name).is_file():
            raise FileNotFoundError(work_dir / name)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sgsl_feature_bundle_") as temporary:
        bundle = Path(temporary) / work_dir.name
        bundle.mkdir()
        for name in REQUIRED_DIRECTORIES:
            shutil.copytree(work_dir / name, bundle / name)
        for name in SAFE_JSON_FILES:
            source = work_dir / name
            if source.exists():
                shutil.copy2(source, bundle / name)

        manifest = sanitize_rows(read_csv(work_dir / "derived_manifest.csv"))
        splits = sanitize_rows(read_csv(work_dir / "loso_splits.csv"))
        write_csv(bundle / "derived_manifest.csv", manifest)
        write_csv(bundle / "loso_splits.csv", splits)

        identity = json.loads((work_dir / "dataset_fingerprint.json").read_text(encoding="utf-8"))
        identity["derived_manifest_sha256"] = sha256_file(bundle / "derived_manifest.csv")
        identity["loso_splits_sha256"] = sha256_file(bundle / "loso_splits.csv")
        (bundle / "dataset_fingerprint.json").write_text(
            json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        temporary_zip = output.with_suffix(output.suffix + ".partial")
        temporary_zip.unlink(missing_ok=True)
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(bundle.parent).as_posix())
        temporary_zip.replace(output)

    digest = sha256_file(output)
    checksum = output.with_suffix(output.suffix + ".sha256")
    checksum.write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"wrote {output}")
    print(f"sha256 {digest}")
    print(f"dataset fingerprint {identity['dataset_fingerprint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
