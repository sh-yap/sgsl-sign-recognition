# Runtime and research artifacts

## Included website bundle

`runtime/sgsl_v3/` is included directly in Git. It contains six cleaned fold-1
checkpoints (scratch and FT2 + hand dropout, three seeds each), matching completion
metadata, two pinned MediaPipe models, and 288 front-view Learning references.
The website loads this ensemble by default. See [startup instructions](../demo/README.md#start).

`bundle.json` records every runtime file checksum and original artifact hashes.
Training parameter tensors and landmark arrays are unchanged; checkpoint metadata
fingerprints and reference archive hashes change because private paths and
unneeded NPZ metadata were removed. References use `sgsl_runtime_references_v1`,
with a separate reference fingerprint linked to the original V3 dataset identity.
The package is an inference subset, not a reconstructed full training dataset.

Only participant codes are retained for Learning grouping. No identity mapping,
source videos, local source paths, or credentials are included in this bundle.
Participant-coded motion data is not a claim of complete anonymity. Existing
teaching videos remain in `demo/static/assets/learning/`. See [asset notices](runtime/THIRD_PARTY_NOTICES.md).

## Rebuild the website bundle

With the original private feature and model folders available:

```powershell
python scripts/data/package_sgsl_runtime.py --output artifacts/runtime/sgsl_v3-new
```

The exporter refuses to overwrite an existing directory. It checks original
hashes, class/fold/model contracts, all eight reference signers per sign, and
array/tensor equality. Review and test the new bundle before replacing a release.
Do not edit original research weights or relabel the runtime subset as the full
research dataset. The rebuild command is not needed to run the submitted website.

## Full research reproduction

Original six demo checkpoints: `outputs/team_experiments/hand_extraction_v3_selected/`.
Full V3 feature dataset: `dataset/features/sgsl_hand_extraction_v3_selected/`.
These originals remain ignored. The website subset omits side views, active
training caches, and LOSO split tables. Eight-fold rescoring requires 48 completed
runs including saved predictions, or retraining from the full feature bundle.
See [the research reproduction guide](../REPRODUCIBILITY.md).

The original selected V3 fingerprint is
`45ac65ee3cae77cb8628698fbd1e40afe5fed321f9a511281befadca65816854`.

## V2 feature packaging

`python scripts/data/package_sgsl_features.py` remains the historical controlled
V2 handoff tool. It does not create the website bundle and does not guarantee
that every embedded metadata field is anonymized for public release.
