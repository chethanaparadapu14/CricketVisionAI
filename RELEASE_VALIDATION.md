# CricketVision AI — Development Release v1.5

## Project

Automated Wicket-Taking Delivery Analysis Using Computer Vision.

This release preserves the original trained scoreboard, ball,
pitch and bowling-phase models.

## Improvements

- Optional experimental PP-OCRv5 Mobile CPU recognition.
- Original PP-OCRv6 Medium recognition remains available.
- Separate OCR profile identities for checkpoint handling.
- Session-specific previous analysis history.
- Downloadable highlights and selected analysis reports.
- Simplified public website interface.
- Hosted video size, duration and resource protection.
- Timeout protection for the main hosted backend process.

## Validation results

Historical cached regression:
- Six datasets reproduced their reference candidate counts.
- Existing cached event records remained unchanged.
- One split-scoreboard dataset requires video-based testing.

Fresh OCR comparison:
- Three reference scores matched.
- Standard OCR mean: 78.4 seconds per sample.
- Experimental fast OCR mean: 6.96 seconds per sample.
- Measured speed improvement: approximately 11.27 times.

Fresh end-to-end test:
- Input: 75-second cricket video segment.
- Device: CPU.
- Processing profile: Fast CPU experimental.
- Total processing time: approximately 16.11 minutes.
- OCR samples: 150.
- Scoreboard-positive samples: 142.
- Raw score samples: 135.
- Score format agreement: approximately 99.24 percent.
- Wicket candidates: 4.
- Localized deliveries: 4.
- Extracted delivery clips: 4.
- Candidate trajectories: 3.
- Selected ball observations: 36.
- Bounce candidates: 2.
- Wicket context clips: 4.
- Generated MP4 files successfully decoded: 8.

Actual generated results were used to test the website
dashboard, session history and highlight archive export.

These figures describe processing coverage and internal
consistency, not independently established prediction accuracy.

## Deployment configuration

Local application:
- Maximum configured upload size: 1024 MB.
- Standard OCR remains the default.

Hosted application:
- Public interface browsing does not require an access code.
- Video uploads require authorized access.
- Initial effective upload limit: 50 MB.
- Video duration limit: approximately 90 seconds.
- Fast CPU OCR is the default experimental profile.
- One main analysis at a time.
- Main backend processing timeout: 25 minutes.

The hosted limits are conservative operating settings,
not independently measured cloud capacity guarantees.

## Remaining limitations

- Full-length fresh inference remains unvalidated for this release.
- A 1 GB upload has not been tested.
- Actual hosted inference must still be verified after deployment.
- Wicket, ball and bounce candidates require visual review.
- Physical line and length measurements are not independently
  calibrated or verified.
- Analysis history is session-specific, not account-based storage.
- Downloaded highlight archives can be retained locally.
- Automatic server-side retention and cleanup remain unfinished.
- The main backend timeout does not cover every supplementary
  replay processing operation.
- Full browser-level privacy and security testing remains pending.

## Privacy

Private test footage, generated validation videos, runtime
checkpoints and access credentials are not part of this release.
Users should process only footage they have permission to use.


## v1.5.1 — Short-video validation correction

The original validator required three supporting
30-second time windows, which could reject readable
short videos.

A conservative adaptive fallback now evaluates short
observation spans of 15 to 60 seconds when temporal
coverage is the only failed standard validation check.

The fallback requires:
- At least 95 percent global format agreement.
- At least 90 percent agreement per adaptive window.
- Three supporting windows.
- Sufficient distinct supporting timestamps.
- No conflicting windows.
- Existing distinct-score support requirements.

The original validation remains the first recognition
route. Existing wicket tracking rules and trained
models remain unchanged.

Fresh validation on a previously rejected 30-second clip:
- 61 OCR samples processed.
- 55 scoreboard-positive observations.
- 51 raw score observations.
- 97.92 percent score-format agreement.
- Two wicket candidates.
- Two localized deliveries.
- Two candidate trajectories.
- Twenty ball observations.
- One pitch-supported bounce candidate.
- Two context highlights.
- Four generated video files successfully decoded.
- Approximately 7.7 minutes of CPU processing.

Historical cached regression: six passed, one deferred.
Previous cached event records remained unchanged.

These results do not establish independent prediction
accuracy. Hosted retesting and visual verification
remain necessary.


## v1.6 — Interactive Pitch Intelligence

Added an interactive pitch-relative visualization
inside the existing Pitch geometry dashboard tab.

Features:
- Individual wicket trajectory selection.
- Camera-scene separation.
- Frame-matched pitch-relative ball observations.
- Confidence-based interactive observation markers.
- Pitch-supported bounce candidate markers.
- Conditional top-down bounce projection when
  supported by available geometry evidence.
- Preservation of existing analytics and saved history.

Validation using existing real analysis results:
- 30-second dataset: 20 of 20 observations represented.
- 75-second dataset: 34 of 36 observations represented.
- Combined coverage: 54 of 56 observations.
- Five individual trajectory charts generated.
- Interactive dashboard tests passed.
- Wicket selection and bounce marker tests passed.
- Saved history and export interface preserved.

The figures describe visualization coverage,
not independently established prediction accuracy.

Pitch-relative coordinates represent image-space
positions relative to detected pitch bounding boxes.

They are not calibrated physical coordinates or
verified three-dimensional trajectories.

Physical projections are withheld when reliable
geometry evidence is unavailable.

No additional inference, model retraining or
backend recognition changes were required.

Live v1.6 visualization verification remains pending.


## v1.7 — Professional Pitch Trajectory View

Presentation enhancements:
- Schematic cricket pitch, creases and stumps.
- Ball movement direction arrows.
- First and final observation markers.
- Existing bounce markers and confidence scale.
- Original observed coordinates preserved.

Validation:
- Five real trajectory charts tested.
- 54 pitch-relative observations preserved.
- Three bounce candidate markers preserved.
- Original four trained models unchanged.
- Core recognition and tracking backend unchanged.

The pitch markings are schematic references.
The visualization is not a physically calibrated
trajectory or Hawk-Eye reconstruction.

First and final observations do not establish
release or wicket impact locations.

Independent prediction accuracy, physical calibration
and live v1.7 verification remain outstanding.
