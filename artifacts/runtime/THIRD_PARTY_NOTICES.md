# Runtime assets

The two unmodified MediaPipe Task model files are supplied by Google/MediaPipe:

- `pose_landmarker_full.task`: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
- `hand_landmarker.task`: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

The MediaPipe Apache 2.0 license is included in [APACHE-2.0.txt](APACHE-2.0.txt).
Project and model documentation: https://github.com/google-ai-edge/mediapipe,
https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker,
https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker.
Asset checksums are verified against the project's pinned extraction configuration.

The six SgSL classifiers and participant-coded front-view reference arrays are
project-derived research artifacts. References contain body/hand landmark
coordinates, with no source images, audio, individual names, or identity mapping.
They support Learning comparisons and are not a claim of complete anonymity.
This submission does not grant unrestricted rights to the original recordings
or apply the MediaPipe license to participant data. Collection support is
acknowledged to the SIT Sign Language Club.
