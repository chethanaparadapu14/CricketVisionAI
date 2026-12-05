# Final evaluator improvements (candidate patch)

- Separate observed points before/after the selected provisional bounce in the video lab and frame inspector; do not bridge missing frames. Track span coverage and detector confidence are diagnostics, not accuracy. No detector association change, invented positions or retraining.
- Public Instant Demo is a genuine precomputed **aggregate benchmark summary**, not live inference or a full video demo. Private video and reports are not bundled. Live analysis remains unchanged. A full saved demonstration requires rights-cleared assets and separate deployment configuration.
- Available backend CUDA/CPU mode and current processing stage are reported; a job device is shown only if found in the worker log. No fabricated percentage.
- Pitch service exposes real rejection reasons, legacy calibration-case count and advanced candidate-delivery count. Existing geometry acceptance criteria remain unchanged, and the heatmap requires two eligible positions and the service availability flag. Advanced candidates are not promoted to physical pitch positions. Physical calibration and ground contact remain unverified.
- Existing five-minute CPU benchmark: 8 localized candidates, 8 trajectories, 132 observations, 6 provisional bounces across 5 deliveries, 0 mapped pitch positions, 2770.54 seconds wall time. Report file integrity passed for PDF/XLSX/ZIP before this patch; browser/release regression testing is required.

## Final display refinement
- Video Lab connects consecutive observed frames even when the phase color changes.
- Optional dashed links in Video Lab and Pitch Trajectory connect at most two missing frames, subject to endpoint confidence, time consistency, motion threshold and no provisional bounce within the gap. Off by default; camera continuity is not automatically verified. These links do not generate coordinates, modify association or affect analytical exports.
- Replay and half-speed replay play the tracked interval using the existing source video.

## Image-space bounce distribution

Separate 16 x 9 count heatmap from one selected provisional candidate per uniquely identified delivery, supported by an observed position within two pixels. Browser and analytical reports use matching eligibility rules. The benchmark displays coarse aggregate counts derived from five real selected candidates (not footage). No camera alignment, pitch metres, physical contact or accuracy is claimed. Existing physical pitch calibration and heatmap gates are unchanged.

## Assisted pitch mapping
Optional browser-local manual calibration from exact selected candidate frames. Four crease intersections fit a homography; two held-out stump bases check consistency. No extrapolation beyond the marked rectangle. At least two accepted deliveries are needed for a count heatmap. This is conditional, not independently calibrated or ground-contact verified. Separate JSON export; automatic reports and grid heatmap remain unchanged. Private frames use the existing job owner check.

## Conditional reference projection and professional display
Two manually estimated reference-frame mappings from the existing five-minute benchmark (I1_W02 and I2_W06). Four popping/return intersections fitted; separate bowling-crease intersections checked (maximum residual 3.2 reference pixels). Near-left intersection in I1_W02 estimated from visible segments. Accepted exploratory affine camera alignment, not independent camera calibration. Candidate centers projected onto assumed ground plane; physical contact and metric accuracy unverified. Exact source hash and candidate identity gate the reference records on live views. The public benchmark contains aggregate derived coordinates and landmark evidence only, no private frames. Professional pitch schematic offers raw count bins and fixed-size marker halos, not statistical density, and standalone SVG/JSON downloads. Assisted mappings share the same display. Existing automatic calibration and PDF/XLSX/ZIP reports unchanged; these reference projections are not included in those reports.


## Workspace navigation correction
All seven sidebar destinations exist in both empty/benchmark and loaded-analysis states. The public-safe benchmark stays expanded when no analysis is loaded; Tracking, Pitch and Export link to its actual content. Video Lab explicitly requires an accessible completed analysis and offers History and Upload links. Validation shows benchmark limitations. Active navigation follows the URL fragment. No changes to inference, session authorization, private video access or model weights. Browser end-to-end verification remains required.
