# Private artifact handoff

Large or participant-derived artifacts are not stored in ordinary Git history.
Share them only through an access-controlled location approved for the project.

Do not zip the working feature directory directly: its local manifest retains
private source-video paths for provenance. Build a sanitized package instead:

```powershell
python scripts/data/package_sgsl_features.py
```

This writes an ignored ZIP and SHA-256 file under `artifacts/packages/`. Upload
those files to the team's private release or approved storage location.

## SgSL V2 feature bundle

Expected extraction directory:

`dataset/features/sgsl_adaptation_v2_stride1_posefull`

Registered dataset fingerprint:

`c211a93ddaeb195ae67f5f9e3b118b16b6eeb25bb48fb8a53a71735ef318a001`

The bundle must contain:

- `landmarks/` with 864 raw landmark NPZ files
- `active_landmarks/` with 864 interval-cropped NPZ files
- `models/` with the pinned pose and hand model assets
- `derived_manifest.csv`
- `loso_splits.csv`
- `feature_config.json`
- `dataset_fingerprint.json`
- validation and preparation JSON records

Validate a received bundle without private source videos:

```powershell
python scripts/data/prepare_sgsl_dataset.py `
  --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --validate-features-only
```

This verifies feature hashes, embedded source hashes, model hashes, shapes,
finite values, intervals, signer/class/view counts, active caches, LOSO split
separation, and the canonical dataset fingerprint. It intentionally does not
re-read unavailable source videos; use the default strict local workflow when
those videos are present.

Do not place access tokens or private download URLs in this repository.
