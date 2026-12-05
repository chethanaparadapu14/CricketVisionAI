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
