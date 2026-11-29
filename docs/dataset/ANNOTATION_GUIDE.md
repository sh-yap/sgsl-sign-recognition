# Dataset annotation guide

## Annotation unit

The source unit is one prompted recording from one volunteer signer. Each
source recording contains three sequential camera views. Processing produces
three view clips, and the annotation unit used by the model is one processed
view clip.

## Annotation fields

| Field | Meaning | Public status |
|---|---|---|
| `label` | Normalised target sign/gloss | Aggregate only |
| `variant` | Variant of a semantic class, when applicable | Aggregate only |
| `view` | `front`, `left`, or `right` | Aggregate only |
| `signer` | Internal participant grouping used for leakage-safe splits | Withheld |
| `recording` | Internal prompted-recording identifier | Withheld |
| `segment_start_seconds` | Start of a view in the source recording | Withheld |
| `segment_end_seconds` | End of a view in the source recording | Withheld |
| source/output paths | Local processing provenance | Withheld |
| technical media fields | Codec, dimensions, frame rate, and duration | Private manifest only |

## Labelling rules

1. Use the supplied prompted word as the initial label.
2. Normalise label text to lowercase snake case.
3. Preserve a meaningful variant separately rather than treating it as a new
   semantic class. The two `full` recordings are represented as variants of
   the same `full` class.
4. Assign exactly one of `front`, `left`, or `right` to each processed clip.
5. Keep all three views from a source recording together in any train,
   validation, or test split.
6. Keep every recording from a held-out signer outside the training split when
   evaluating generalisation to unseen people.
7. Do not infer or record demographic or sensitive attributes that are not
   necessary for the stated project purpose.

## Quality control

The project team manually reviewed every source recording before inclusion and
verified that:

- the performed sign, prompted word, and stored label agree;
- all three view segments exist and contain frames;
- the segments are in the expected front/left/right order;
- the signer is sufficiently visible for the intended landmark extraction;
- no unrelated person or unintended personal information is visible; and
- any rejected or re-recorded sample is documented privately without placing
  identifying notes in the public metadata.

The completed annotation covers the verified sign class, recording variant,
and front/left/right view. These annotations were used to organise the private
manifest and prepare the model inputs.
