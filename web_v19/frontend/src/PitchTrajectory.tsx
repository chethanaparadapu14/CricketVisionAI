
import { useEffect, useRef, useState } from "react";

type Data = Record<string, unknown>;

type Point = {
  frame: number;
  time: number;
  x: number;
  y: number;
  confidence?: number;
};

function object(value: unknown): Data {
  return value && typeof value === "object"
    ? value as Data
    : {};
}

function number(value: unknown): number {
  return typeof value === "number"
    ? value
    : NaN;
}

function pointsOf(event: Data): Point[] {

  const advanced = object(event.advanced);

  const trajectory = advanced.trajectory;

  if (!Array.isArray(trajectory)) return [];

  return trajectory
    .map(raw => {
      const p = object(raw);

      return {
        frame: number(p.frame),
        time: number(p.time),
        x: number(p.x),
        y: number(p.y),
        confidence: number(p.confidence)
      };
    })
    .filter(p =>
      Number.isFinite(p.frame) &&
      Number.isFinite(p.time) &&
      Number.isFinite(p.x) &&
      Number.isFinite(p.y) &&
      p.time >= 0
    )
    .sort((a, b) => a.frame - b.frame);
}

export default function PitchTrajectory(props: Data) {

  const analysis = object(props.analysis);
  const source = object(analysis.source);

  const width = number(source.width);
  const height = number(source.height);

  const events = Array.isArray(analysis.events)
    ? analysis.events.map(object)
    : [];

  const eligible = events.filter(
    event => pointsOf(event).length > 0
  );

  const preferred = props.selectedEvent
    ?? props.selected
    ?? props.event
    ?? props.selectedEventId;

  const preferredId = typeof preferred === "string"
    ? preferred
    : object(preferred).event_id;

  const [chosen, setChosen] = useState("");
  const [frameIndex, setFrameIndex] = useState(-1);
  const [fullTrack, setFullTrack] = useState(false);
  const [ready, setReady] = useState(false);
  const [videoError, setVideoError] = useState(false);

  const video = useRef<HTMLVideoElement>(null);

  const event = eligible.find(
    item => item.event_id === chosen
  ) ?? eligible.find(
    item => item.event_id === preferredId
  ) ?? eligible[0] ?? {};

  const eventId = String(event.event_id ?? "");

  const advanced = object(event.advanced);

  const track = pointsOf(event).filter(
    point =>
      point.x >= 0 && point.x <= width &&
      point.y >= 0 && point.y <= height
  );

  const bounceFrame = number(
    advanced.top_provisional_bounce_frame
  );

  const bounceIndex = track.findIndex(
    point => point.frame === bounceFrame
  );

  const defaultIndex = bounceIndex >= 0
    ? bounceIndex
    : Math.floor(track.length / 2);

  const index = frameIndex >= 0
    ? Math.min(frameIndex, track.length - 1)
    : defaultIndex;

  const selectedPoint = track[index];

  const target = selectedPoint?.time ?? 0;

  const jobId = typeof props.jobId === "string"
    ? props.jobId
    : "";

  const url = jobId && jobId !== "saved"
    ? "/api/jobs/" + encodeURIComponent(jobId) + "/video"
    : "/api/video";

  function seek() {

    const element = video.current;

    if (!element || element.readyState < 1) return;

    setReady(false);

    if (
      Math.abs(element.currentTime - target) < 0.001 &&
      element.readyState >= 2 &&
      !element.seeking
    ) {
      setReady(true);
      return;
    }

    try {
      element.currentTime = target;
    } catch {
      setVideoError(true);
    }
  }

  useEffect(() => {

    setChosen("");
    setFrameIndex(-1);

  }, [source.sha256, preferredId]);

  useEffect(() => {

    setFrameIndex(-1);

  }, [eventId]);

  useEffect(() => {

    setVideoError(false);

  }, [url]);

  useEffect(() => {

    seek();

  }, [url, target]);

  if (!eligible.length) return null;

  if (
    !selectedPoint ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {

    return (
      <section>
        <h2>Pitch Trajectory</h2>
        <p>Required image geometry is unavailable.</p>
      </section>
    );
  }

  const visible = fullTrack
    ? track
    : track.filter(
        point => Math.abs(point.time - target) <= 0.35
      );

  const marker = track.find(
    point => point.frame === bounceFrame
  );

  const radius = Math.max(3, width * 0.003);

  const markerVisible = marker && visible.some(
    point => point.frame === marker.frame
  );

  return (
    <section style={{
      padding: 18,
      margin: "18px 0",
      border: "1px solid #285c49",
      borderRadius: 14,
      background: "#10251d",
      color: "#e5f7ed"
    }}>

      <h2 style={{ marginTop: 0 }}>
        Pitch Trajectory
      </h2>

      <p style={{ color: "#9db8a9" }}>
        Observed ball coordinates over the actual
        delivery video reference frame.
      </p>

      <div style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        flexWrap: "wrap",
        marginBottom: 14
      }}>

        <label>
          Delivery{" "}
          <select
            value={eventId}
            onChange={event => {
              setChosen(event.target.value);
              setFrameIndex(-1);
            }}
          >
            {eligible.map(item => (
              <option
                key={String(item.event_id)}
                value={String(item.event_id)}
              >
                {String(item.event_id)}
              </option>
            ))}
          </select>
        </label>

        <label>
          <input
            type="checkbox"
            checked={fullTrack}
            onChange={event =>
              setFullTrack(event.target.checked)
            }
          />
          {" "}Show complete observed track
        </label>

      </div>

      <div style={{
        position: "relative",
        width: "100%",
        aspectRatio: width + "/" + height,
        background: "#081611",
        overflow: "hidden",
        borderRadius: 10
      }}>

        <video
          key={url}
          ref={video}
          src={url}
          preload="auto"
          muted
          playsInline
          onLoadedMetadata={seek}
          onLoadedData={() => {
            if (
              video.current &&
              Math.abs(
                video.current.currentTime - target
              ) <= 0.05 &&
              !video.current.seeking
            ) {
              setReady(true);
            }
          }}
          onSeeking={() => setReady(false)}
          onSeeked={() => {
            if (
              video.current &&
              Math.abs(
                video.current.currentTime - target
              ) <= 0.05
            ) {
              setReady(true);
            }
          }}
          onError={() => {
            setVideoError(true);
            setReady(false);
          }}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "contain"
          }}
        />

        {ready && !videoError && (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none"
            }}
          >

            {visible.map((point, i) => {

              if (!i) return null;

              const previous = visible[i - 1];

              // Do not bridge missing tracking frames.
              if (
                point.frame - previous.frame > 1 ||
                point.frame <= previous.frame
              ) return null;

              return (
                <line
                  key={"line-" + i}
                  x1={previous.x}
                  y1={previous.y}
                  x2={point.x}
                  y2={point.y}
                  stroke="#72ffd1"
                  strokeWidth={radius * 0.65}
                  strokeDasharray={
                    `${radius * 2} ${radius}`
                  }
                />
              );
            })}

            {visible.map((point, i) => (
              <circle
                key={"point-" + i}
                cx={point.x}
                cy={point.y}
                r={radius}
                fill="#72ffd1"
                stroke="#09291e"
                strokeWidth={1}
              />
            ))}

            {markerVisible && marker && (
              <circle
                cx={marker.x}
                cy={marker.y}
                r={radius * 2.4}
                stroke="#ff8a63"
                strokeWidth={radius * 0.6}
                fill="none"
              />
            )}

            <circle
              cx={selectedPoint.x}
              cy={selectedPoint.y}
              r={radius * 1.8}
              stroke="white"
              strokeWidth={radius * 0.5}
              fill="#23d89d"
            />

          </svg>
        )}

        {(!ready || videoError) && (
          <div style={{
            position: "absolute",
            bottom: 12,
            left: 12,
            padding: 8,
            background: "#081611",
            borderRadius: 6
          }}>
            {videoError
              ? "Reference video unavailable"
              : "Loading selected video frame..."}
          </div>
        )}

      </div>

      <div style={{
        marginTop: 16,
        display: "grid",
        gap: 8
      }}>

        <label>
          Inspect observed frame: {selectedPoint.frame}
        </label>

        <input
          aria-label="Inspect observed ball frame"
          type="range"
          min={0}
          max={track.length - 1}
          step={1}
          value={index}
          onChange={event =>
            setFrameIndex(Number(event.target.value))
          }
          style={{ width: "100%" }}
        />

        <div style={{
          display: "flex",
          gap: 8,
          flexWrap: "wrap"
        }}>
          <button
            disabled={index <= 0}
            onClick={() => setFrameIndex(index - 1)}
          >
            Previous
          </button>

          <button
            disabled={index >= track.length - 1}
            onClick={() => setFrameIndex(index + 1)}
          >
            Next
          </button>

          <button
            disabled={bounceIndex < 0}
            onClick={() => setFrameIndex(bounceIndex)}
          >
            View bounce candidate
          </button>
        </div>

        <p>
          Time: {target.toFixed(3)} s
          {" · "}X: {selectedPoint.x.toFixed(1)} px
          {" · "}Y: {selectedPoint.y.toFixed(1)} px
          {" · "}Observations: {track.length}
        </p>

        <div style={{
          display: "flex",
          gap: 18,
          flexWrap: "wrap",
          fontSize: 13
        }}>
          <span style={{ color: "#72ffd1" }}>
            ● Observed image coordinates
          </span>

          <span style={{ color: "#ff8a63" }}>
            ○ Provisional bounce candidate
          </span>
        </div>

        {!marker && (
          <p>No eligible bounce marker is available.</p>
        )}

        <small style={{ color: "#9db8a9" }}>
          Image-space visualization only.
          Points from different frames are displayed
          over one reference frame. Camera movement
          or cuts may affect alignment. Dashed lines
          connect consecutive observed frames only.
          This is not a calibrated 3D reconstruction
          or verification of physical ground contact.
        </small>

      </div>

    </section>
  );
}
