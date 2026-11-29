# ASL source dataset acquisition and curation

## Role in the project

The transfer-learning experiment uses two distinct data sources:

- **ASL source domain:** an acquired and curated subset of the existing WLASL
  dataset, used to train and evaluate the source classifier;
- **SgSL target domain:** the team's own multi-view recordings collected with
  support from the SIT Sign Language Club, used for SgSL adaptation and
  evaluation.

The ASL videos were not recorded by the project team. The team's contribution
was acquiring, auditing, curating, splitting, and processing the existing WLASL
data for the ASL-to-SgSL transfer experiment.

## Acquisition

The project used WLASL v0.3 metadata and a local Kaggle WLASL video mirror. The
official metadata contains 21,083 historical video records across the full
WLASL vocabulary; 11,980 MP4 files were available in the local mirror.

The English glosses in WLASL were normalised and compared with entry names in
the SgSL Sign Bank. This produced 775 shared English concepts. A shared English
concept means that both resources contain the same meaning; it does not imply
that ASL and SgSL use the same handshape or movement.

## Candidate selection

A shared concept entered the ASL candidate pool only when it had:

1. at least 10 locally available WLASL clips;
2. at least 8 annotated WLASL signer IDs;
3. clips from at least 4 original source websites;
4. a live matching SgSL Sign Bank entry; and
5. a reachable Sign Bank demonstration for the transfer comparison.

These requirements produced 51 candidate classes containing 569 local WLASL
clips.

## Verification and curation

The team reviewed the candidate videos and confirmed that each retained video
was readable and matched its assigned gloss. The automated media audit decoded
every frame, recorded a SHA-256 file hash and visual fingerprint, and checked
for damaged or repeated videos.

The audit excluded:

- 13 truncated or damaged videos;
- 21 same-label visual near-duplicates;
- 4 same-label exact duplicates; and
- 2 byte-identical videos carrying conflicting labels.

After these checks, 529 of the 569 candidate clips remained usable. The final
optimisation selected the largest feasible signer-independent vocabulary: 35
classes containing 368 WLASL clips.

## Final ASL split

| Split | Clips | Purpose |
|---|---:|---|
| Training | 298 | Train the ASL source classifier |
| Validation | 35 | Select the model configuration and stopping point |
| Test | 35 | Evaluate the selected ASL classifier |
| **Total** | **368** | **35 semantic classes** |

The signer IDs in training, validation, and test are globally disjoint. Each
class has at least eight training clips from at least six training signer IDs,
plus one validation and one test clip. No prediction or accuracy value was used
to choose the classes or split.

## Annotations and provenance

WLASL supplied the original gloss, signer ID, source URL, person bounding box,
and original split metadata. The project added or derived:

- normalised glosses aligned with the 35 SgSL concepts;
- manual label-correctness and usability decisions;
- decode status, frame count, duration, resolution, and frame rate;
- file hashes and visual duplicate fingerprints;
- duplicate/conflict status;
- deterministic signer-independent train/validation/test assignments; and
- MediaPipe landmark paths and extraction status.

The complete audit trail is retained in:

- [`source_manifest.csv`](../../baseline/asl_to_signbank_module_v3/metadata/source_manifest.csv)
- [`media_quality_audit.csv`](../../baseline/asl_to_signbank_module_v3/metadata/media_quality_audit.csv)
- [`duplicate_audit.csv`](../../baseline/asl_to_signbank_module_v3/metadata/duplicate_audit.csv)
- [`selection_summary.json`](../../baseline/asl_to_signbank_module_v3/metadata/selection_summary.json)
- [`selected_classes.csv`](../../baseline/asl_to_signbank_module_v3/metadata/selected_classes.csv)

## Distribution boundary

The raw WLASL mirror is not redistributed in this repository. The repository
retains the derived landmarks, manifests, split assignments, and model
artifacts needed for the assessed experiment, subject to the original dataset
and source-site terms.
