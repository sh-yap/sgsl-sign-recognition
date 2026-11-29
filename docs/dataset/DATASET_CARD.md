# Team-collected SgSL multi-view dataset

## Purpose

This dataset supports the project's isolated-sign recognition experiments and
the evaluation of transfer from ASL data to Singapore Sign Language (SgSL).
This directory publishes aggregate, non-identifying documentation. The full raw
and processed research recordings remain in controlled storage. The website's
35 teaching videos are separate included assets, as described in the
[repository overview](../../README.md#data-and-configuration).

## Collection method

The project team contacted the SIT Sign Language Club to request help with data
collection. The team supplied a fixed list of 35 target words and the recording
instructions. Volunteer signers recruited with the club's support recorded the
prompted signs, and the recordings were provided to the project team for this
academic project.

The club is acknowledged for collection support at organisation level. No
individual member or participant is named, and this acknowledgement does not
imply endorsement of the model or its results.

## Dataset composition

| Item | Aggregate value |
|---|---:|
| Volunteer signers | 8 |
| Semantic sign classes | 35 |
| Source recordings | 288 |
| Views per source recording | 3 |
| Processed view clips | 864 |
| Camera views | front, left, right |

The `full` class has two recorded variants. This accounts for the difference
between 35 semantic classes and 36 prompted recordings per signer.

The aggregate class distribution is recorded in
[`public_class_distribution.csv`](public_class_distribution.csv). It contains
no participant identifier and no row-level link to a recording.

## Annotation procedure

The prompted target word provides the initial class annotation for each source
recording. The project team watched every recording and verified that the
performed sign matched its assigned word before including it in the dataset.
Dataset preparation then:

1. reads the sign label from the controlled recording structure;
2. confirms the manual sign-correctness review;
3. separates each sequential recording into front, left, and right clips;
4. annotates every output clip with its sign label, view, and variant;
5. records technical media and segment information in a private manifest; and
6. validates the expected views and dataset structure before modelling.

The private processing manifest is generated as
`dataset/processed/manifest.csv`. It is deliberately excluded from Git because
it includes participant-linked rows and local source/output paths. The public
files in this directory contain only aggregate statistics derived from that
manifest.

## Published and withheld fields

Published submission metadata:

- aggregate participant, class, recording, and clip counts;
- sign-class names and aggregate counts;
- the three view labels;
- the collection and annotation methodology.

Withheld information:

- raw and processed video or audio;
- faces, names, contact details, student identifiers, or consent records;
- signer aliases or participant codes;
- row-level samples that could reconstruct a participant's contribution;
- local file paths, file names, timestamps, or recording locations; and
- any key mapping internal records to real individuals.

## Access, use, and retention

The identifiable recordings and private manifest are not public dataset
artifacts. Access should be limited to authorised project members and assessors
where that access is within the purpose communicated to participants. The team
should follow the applicable SIT project requirements, consent terms, retention
period, and deletion procedure. Requests for reuse, public release, or a new
research purpose require a fresh review of the original participant notice and
permissions.

## Limitations

- Every included recording was manually checked against its prompted sign. The
  labels therefore represent team-verified prompted recordings.
- The small volunteer cohort may not represent the wider SgSL community.
- Multiple views from one source recording are correlated and must remain in
  the same data split.
- Model evaluation should use signer-independent splits to avoid identity
  leakage between training and testing.

