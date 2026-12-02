def extract_context_clips(ANALYSIS_DIR, refined, fresh_points_df, events, info, fps, local_match03):
    import subprocess
    import math
    import pandas as pd

    print("=" * 60)
    print("PHASE 58B - WICKET CONTEXT EXTRACTION")
    print("=" * 60)

    CONTEXT_DIR = ANALYSIS_DIR / "context_clips"

    CONTEXT_DIR.mkdir(exist_ok=True)

    context_results = []

    for _, event in refined.iterrows():

        event_id = event["event_id"]

        track = fresh_points_df[
            fresh_points_df["event_id"] == event_id
        ]

        score_event = events[
            events["event_id"] == event_id
        ]

        start = float(event["refined_start"])

        end = float(event["refined_end"])

        if not track.empty:

            start = min(
                start,
                float(track.timestamp.min()) - 2.0
            )

            end = max(
                end,
                float(track.timestamp.max()) + 2.0
            )

        if not score_event.empty:

            anchor = float(
                score_event.iloc[0]["refined_timestamp"]
            )

            end = max(end, anchor + 0.5)

        start = max(0.0, start)

        end = min(info["duration"], end)

        duration = end - start

        output = CONTEXT_DIR / (
            f"{event_id}_context.mp4"
        )

        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-xerror",
            "-y",
            "-ss", f"{start:.6f}",
            "-i", str(local_match03),
            "-t", f"{duration:.6f}",
            "-map", "0:v:0",
            "-map", "0:a?",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "20",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(output)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        verified = False

        actual_duration = None

        if (
            result.returncode == 0
            and output.exists()
            and output.stat().st_size > 0
        ):

            verification = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v", "error",
                    "-xerror",
                    "-i", str(output),
                    "-map", "0:v:0",
                    "-f", "null",
                    "-"
                ],
                capture_output=True,
                text=True
            )

            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=duration",
                    "-of", "default=nw=1:nk=1",
                    str(output)
                ],
                capture_output=True,
                text=True
            )

            try:

                actual_duration = float(
                    probe.stdout.strip()
                )

            except ValueError:

                pass

            verified = (
                verification.returncode == 0
                and actual_duration is not None
                and abs(
                    actual_duration - duration
                ) <= max(0.15, 2 / fps)
            )

        context_results.append({
            "event_id": event_id,
            "start": start,
            "end": end,
            "requested_duration": duration,
            "actual_duration": actual_duration,
            "filename": output.name,
            "status": (
                "Success"
                if verified
                else "Review required"
            ),
            "delivery_content_verified": False,
            "error": result.stderr
        })

        print(
            event_id,
            "| Duration:", round(duration, 2),
            "|", context_results[-1]["status"],
            flush=True
        )

    context_df = pd.DataFrame(context_results)

    context_df.to_csv(
        ANALYSIS_DIR / "context_clip_summary.csv",
        index=False
    )

    print("\nCONTEXT EXTRACTION SUMMARY")

    print(
        context_df.drop(
            columns=["error"]
        ).round(3).to_string(index=False)
    )

    print("\nTotal context clips:", len(context_df))

    print(
        "Successful clips:",
        int((context_df.status == "Success").sum())
    )

    print("Output folder:", CONTEXT_DIR)

    print("\nPHASE 58B COMPLETE")
    return context_df
