import PitchTrajectory from "./PitchTrajectory";
import BenchmarkDemo from "./BenchmarkDemo";
import { phaseColor, consecutive, shortGapLink, trackQuality } from "./trajectoryQuality";
import AnalysisHistory from "./AnalysisHistory";
import PitchAnalytics from './PitchAnalytics';
import AdvancedAnalytics from './AdvancedAnalytics';
import {
  useEffect,
  useRef,
  useState
} from 'react';

import {
  Activity,
  UploadCloud,
  Video,
  Target,
  Layers3,
  Download,
  ShieldCheck,
  AlertCircle,
  RefreshCw,
  Crosshair,
  Clock3,
  Play,
  Database
} from 'lucide-react';

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip
} from 'recharts';

import { api } from './api';

import type {
  Analysis,
  Capabilities,
  Delivery,
  Job
} from './types';

const activeStates = [
  'uploading',
  'queued',
  'running'
];

const fmt = (value: number | undefined) =>
  typeof value === 'number'
    && Number.isFinite(value)
    ? value.toLocaleString()
    : '—';

function Metric({
  name,
  value,
  detail
}: {
  name: string;
  value: string;
  detail: string;
}) {
  return (
    <article className="metric">
      <span>{name}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </article>
  );
}

function VideoLab({
  analysis,
  event,
  jobId
}: {
  analysis: Analysis;
  event: Delivery | undefined;
  jobId?: string;
}) {

  const video = useRef<HTMLVideoElement>(null);

  const [time, setTime] = useState(0);
  const [overlay, setOverlay] = useState(true);
  const [showLinks, setShowLinks] = useState(false);
  const replayEnd = useRef<number | null>(null);
  const [replayError, setReplayError] = useState('');
  const [metadataReady, setMetadataReady] =
    useState(false);

  const [videoError, setVideoError] =
    useState('');

  const width = analysis.source.width;
  const height = analysis.source.height;
  const fps = analysis.source.fps;

  const trajectory = (
    event?.advanced?.trajectory ?? []
  ).filter(p =>
    Number.isFinite(p.x)
    && Number.isFinite(p.y)
    && Number.isFinite(p.time)
    && p.x >= 0 && p.x <= width
    && p.y >= 0 && p.y <= height
  ).sort((a, b) => a.time - b.time);

  const bounces =
    event?.advanced?.provisional_bounces ?? [];
  const bounceFrame = event?.advanced?.top_provisional_bounce_frame;
  const quality = trackQuality(trajectory);

  const coordinatesSupported =
    event?.advanced?.coordinate_system
      ?.toLowerCase() === 'original image pixels';

  const dimensionsValid =
    Number.isFinite(width)
    && Number.isFinite(height)
    && width > 0
    && height > 0;

  useEffect(() => {

    let frame = 0;

    const update = () => {

      if (video.current) {
        const v = video.current;
        if (replayEnd.current !== null && v.currentTime >= replayEnd.current) {
          v.pause();
          replayEnd.current = null;
        }
        setTime(v.currentTime);
      }

      frame = requestAnimationFrame(update);
    };

    frame = requestAnimationFrame(update);

    return () => cancelAnimationFrame(frame);

  }, []);

  useEffect(() => {

    if (metadataReady && video.current && event) {

      video.current.currentTime =
        event.localization.start_seconds;
    }

  }, [event?.event_id, metadataReady]);

  useEffect(() => {
    replayEnd.current = null;
    setShowLinks(false);
    setReplayError('');
    if (video.current) video.current.playbackRate = 1;
  }, [event?.event_id, jobId]);

  function seek(seconds: number) {
    replayEnd.current = null;

    if (
      video.current
      && Number.isFinite(seconds)
    ) {
      video.current.currentTime =
        Math.max(0, seconds);
    }
  }

  async function replayTrack(speed: number) {
    const v = video.current;
    if (!v || !trajectory.length || !metadataReady) return;
    setReplayError('');
    const start = trajectory[0].time;
    const last = trajectory[trajectory.length - 1].time;
    const end = Math.min(v.duration, last + 0.15);
    if (!Number.isFinite(end) || end <= start) return;
    v.pause();
    v.currentTime = start;
    v.playbackRate = speed;
    replayEnd.current = end;
    try { await v.play(); }
    catch { replayEnd.current = null; setReplayError('Replay could not start. Use the video controls.'); }
  }

  const insideDelivery = event
    ? time >= event.localization.start_seconds
      && time <= event.localization.end_seconds
    : false;

  const visiblePoints = insideDelivery
    ? trajectory.filter(p => p.time <= time)
    : [];

  const recent =
    visiblePoints[visiblePoints.length - 1];

  const currentPoint = recent
    && Number.isFinite(fps)
    && fps > 0
    && time - recent.time <= 1.5 / fps
      ? recent
      : undefined;

  // Each adjacent observation pair is independent: a phase change alone
  // must not remove a real consecutive-frame connection.
  const links = visiblePoints.slice(1).flatMap((point, index) => {
    const previous = visiblePoints[index];
    const observed = consecutive(previous, point);
    const candidateFrames = bounces.map(b => b.candidate_frame);
    if (typeof bounceFrame === 'number') candidateFrames.push(bounceFrame);
    return observed || (showLinks && shortGapLink(previous, point, fps, width, height, candidateFrames))
      ? [{previous, point, observed}] : [];
  });

  const showOverlay =
    overlay
    && metadataReady
    && dimensionsValid
    && coordinatesSupported
    && !videoError;

  return (
    <section className="panel video-panel">

      <div className="section-heading">
        <div>
          <div className="eyebrow">
            VIDEO INTELLIGENCE
          </div>
          <h2>Synchronized Video Lab</h2>
        </div>

        <label className="toggle">
          <input
            type="checkbox"
            checked={overlay}
            onChange={e =>
              setOverlay(e.target.checked)
            }
          />
          Trajectory
        </label>
      </div>

      <div
        className="video-stage"
        style={{
          aspectRatio: dimensionsValid
            ? `${width}/${height}`
            : '16/9'
        }}
      >

        <video
          ref={video}
          src={api.video(jobId)}
          controls
          playsInline
          preload="metadata"
          onLoadedMetadata={() => {

            const v = video.current;

            if (!v) return;

            setMetadataReady(
              v.videoWidth === width
              && v.videoHeight === height
            );

            setVideoError('');
          }}
          onError={() => {
            setVideoError(
              'Video could not be played.'
            );
          }}
        />

        {showOverlay && (
          <svg
            className="trajectory-overlay"
            viewBox={`0 0 ${width} ${height}`}
            aria-hidden="true"
          >

            {links.map(({previous, point, observed}, index) => (
              <line key={index} x1={previous.x} y1={previous.y} x2={point.x} y2={point.y}
                stroke={phaseColor(point.frame, bounceFrame)}
                strokeWidth={Math.max(2, width / 380)} strokeLinecap="round"
                strokeDasharray={observed ? undefined : "8 6"} opacity={observed ? 0.9 : 0.7}/>
            ))}

            {visiblePoints.map((point, index) => (
              <circle
                key={`${point.frame}-${index}`}
                cx={point.x}
                cy={point.y}
                r={Math.max(2, width / 450)}
                fill={phaseColor(point.frame, bounceFrame)}
              />
            ))}

            {currentPoint && (
              <circle
                cx={currentPoint.x}
                cy={currentPoint.y}
                r={Math.max(5, width / 180)}
                fill="#ffffff"
                stroke={phaseColor(currentPoint.frame, bounceFrame)}
                strokeWidth="3"
              />
            )}

            {insideDelivery && bounces
              .filter(b =>
                b.timestamp <= time
                && Number.isFinite(b.x)
                && Number.isFinite(b.y)
              )
              .map((bounce, index) => (
                <circle
                  key={index}
                  cx={bounce.x}
                  cy={bounce.y}
                  r={Math.max(9, width / 100)}
                  stroke="#ff8a63"
                  strokeWidth="3"
                  strokeDasharray="5 3"
                  fill="none"
                />
              ))
            }

          </svg>
        )}

      </div>

      {videoError && (
        <div className="warning">{videoError}</div>
      )}

      {event && overlay && !showOverlay && (
        <p className="muted">
          Overlay requires matching video dimensions
          and supported image coordinates.
        </p>
      )}

      <div className="video-toolbar">
        <span>
          <Clock3 size={15}/>
          {time.toFixed(3)} s
        </span>

        <span>
          Frame {Number.isFinite(fps)
            ? Math.round(time * fps)
            : '—'}
          {' · '}
          {fmt(fps)} FPS
        </span>

        {event && (
          <button
            onClick={() =>
              seek(event.localization.start_seconds)
            }
          >
            <Play size={14}/>
            Delivery start
          </button>
        )}
      </div>

      {event && (
        <div className="delivery-controls">
          <button disabled={!metadataReady || !trajectory.length} onClick={() => void replayTrack(1)}>Replay tracked interval</button>
          <button disabled={!metadataReady || !trajectory.length} onClick={() => void replayTrack(0.5)}>Slow-motion replay (0.5×)</button>
          <label className="toggle"><input type="checkbox" checked={showLinks} onChange={e => setShowLinks(e.target.checked)}/> Estimated short-gap links (same camera view only)</label>
          {replayError && <span role="status">{replayError}</span>}

          <span>
            {quality.observed} observations · {quality.missing} missing frames within track span
          </span>

          {bounces.map((bounce, index) => (
            <button
              key={index}
              className="amber-button"
              onClick={() => seek(bounce.timestamp)}
            >
              Bounce candidate #{index + 1}
            </button>
          ))}

          <a
            href={api.context(event.event_id, jobId)}
            target="_blank"
            rel="noreferrer"
          >
            Open context clip
          </a>
        </div>
      )}

      <p className="fine-print">
        Green: observations up to the selected bounce candidate (or all observations if none).
        Gold: observations after the candidate. Orange rings: provisional candidates.
        Solid lines connect consecutive observed frames. Optional dashed links are estimates
        across at most two missing frames; camera continuity is not automatically verified.
        Enable them only after checking the camera view. They do not change analytical results.
        Physical contact requires independent validation.
      </p>

    </section>
  );
}

export default function App() {

  const [analysis, setAnalysis] =
    useState<Analysis | null>(null);

  const [capabilities, setCapabilities] =
    useState<Capabilities | null>(null);

  const [connected, setConnected] =
    useState(false);

  const [selected, setSelected] =
    useState('');

  const [job, setJob] =
    useState<Job | null>(null);

  const [resultJob, setResultJob] =
    useState<string | undefined>();

  const [file, setFile] =
    useState<File | null>(null);

  const [busy, setBusy] =
    useState(false);

  const [error, setError] =
    useState('');

  const [loading, setLoading] =
    useState(true);

  const [dragging, setDragging] =
    useState(false);

  const inputRef =
    useRef<HTMLInputElement>(null);

  function displayResults(
    payload: Analysis,
    jobId?: string
  ) {

    if (
      !payload
      || !payload.source
      || !payload.summary
      || !Array.isArray(payload.events)
    ) {

      throw new Error(
        'The backend returned an unsupported result schema.'
      );
    }

    setAnalysis(payload);
    setResultJob(jobId);
    setSelected(
      payload.events[0]?.event_id ?? ''
    );
  }

  async function initialize() {

    setLoading(true);
    setError('');

    try {

      const health = await api.health();

      setConnected(health.status === 'ok');

      const cap = await api.capabilities()
        .catch(() => null);

      setCapabilities(cap);

      if (health.results_available) {

        const result = await api.saved();

        displayResults(result);
      }

    } catch (e) {

      setConnected(false);
      setCapabilities(null);

      setError(
        e instanceof Error
          ? e.message
          : String(e)
      );

    } finally {

      setLoading(false);
    }
  }

  useEffect(() => {

    
    void (async () => {

      await initialize();

      const id = new URLSearchParams(
        window.location.search
      ).get('job');

      if (id && /^[a-f0-9]{32}$/.test(id)) {

        try {

          const response = await fetch(
            '/api/jobs/' + id + '/results'
          );

          if (response.ok) {

            displayResults(await response.json(), id);
          }

        } catch {

          setError('Requested live analysis unavailable.');
        }
      }

    })();
    

  }, []);

  useEffect(() => {

    if (!job || !activeStates.includes(job.status)) {
      return;
    }

    let cancelled = false;

    let timer: ReturnType<typeof setTimeout>;

    async function poll() {

      try {

        const updated = await api.job(job!.job_id);

        if (cancelled) return;

        setError('');
        setJob(updated);

        if (updated.results_available) {

          const result = await api.results(
            updated.job_id
          );

          if (cancelled) return;

          displayResults(
            result,
            updated.job_id
          );

          return;
        }

        if (!activeStates.includes(updated.status)) {

          setError(
            updated.error
              || `Analysis ended: ${updated.status}`
          );

          return;
        }

        timer = setTimeout(poll, 2000);

      } catch (e) {

        if (cancelled) return;

        setError(
          'Status check failed: '
          + (
            e instanceof Error
              ? e.message
              : String(e)
          )
        );

        timer = setTimeout(poll, 5000);
      }
    }

    timer = setTimeout(poll, 1000);

    return () => {

      cancelled = true;
      clearTimeout(timer);
    };

  }, [job?.job_id]);

  function chooseFile(candidate?: File) {

    setError('');

    if (!candidate) return;

    if (!candidate.name.toLowerCase().endsWith('.mp4')) {

      setError('Please choose an MP4 video.');
      return;
    }

    if (candidate.size === 0) {

      setError('The selected video is empty.');
      return;
    }

    if (
      capabilities
      && candidate.size >
        capabilities.maximum_upload_bytes
    ) {

      setError('The video exceeds the upload limit.');
      return;
    }

    setFile(candidate);
  }

  const processing =
    !!job && activeStates.includes(job.status);

  async function submit() {

    if (
      !file
      || busy
      || processing
      || !capabilities?.live_analysis_enabled
    ) {
      return;
    }

    setBusy(true);
    setError('');

    try {

      const created = await api.upload(file);

      setJob(created);

      if (created.results_available) {

        displayResults(
          await api.results(created.job_id),
          created.job_id
        );

      } else if (
        !activeStates.includes(created.status)
      ) {

        setError(
          created.error
          || `Analysis status: ${created.status}`
        );
      }

    } catch (e) {

      setError(
        e instanceof Error
          ? e.message
          : String(e)
      );

    } finally {

      setBusy(false);
    }
  }

  const event = analysis?.events.find(
    e => e.event_id === selected
  );

  const summary = analysis?.summary;

  const chartData = analysis?.events.map(e => ({
    name: e.event_id,
    Legacy: e.legacy?.fresh_observations ?? null,
    Advanced: e.advanced?.observations ?? null
  })) ?? [];

  const points = event?.advanced?.trajectory ?? [];

  const bounces =
    event?.advanced?.provisional_bounces ?? [];

  const rejected =
    event?.advanced?.rejected_bounces ?? [];

  return (
    <div className="app-shell">

      <aside className="sidebar">

        <div className="brand">
          <Activity size={28}/>
          <div>
            CRICKETVISION
            <span>AI ANALYTICS STUDIO</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          <a href="#overview">
            <Layers3 size={18}/> Overview
          </a>
          <a href="#upload">
            <UploadCloud size={18}/> New Analysis
          </a>
          <a href="#video-lab">
            <Video size={18}/> Video Lab
          </a>
          <a href="#tracking">
            <Activity size={18}/> Tracking Analytics
          </a>
          <a href="#pitch">
            <Crosshair size={18}/> Pitch Intelligence
          </a>
          <a href="#exports"><Download size={18}/> Export Center</a>
          <a href="#validation">
            <ShieldCheck size={18}/> Validation
          </a>
        </nav>

        <div className="sidebar-footer">
          <span>RESEARCH EDITION</span>
          <strong>CricketVision AI · V2.0 RC2</strong>
          <small>Evidence-based cricket analysis</small>
        </div>

      </aside>

      <main className="workspace" id="overview">
<AnalysisHistory />


        <header className="topbar">
          <div className="eyebrow">
            COMPUTER VISION / CRICKET ANALYTICS
          </div>

          <div className={
            connected
              ? 'connection online'
              : 'connection offline'
          }>
            <i/>
            {loading
              ? 'Connecting'
              : connected
                ? 'API connected'
                : 'API unavailable'}
          </div>
        </header>

        <div className="hero">
          <div>
            <div className="eyebrow green">
              AI-POWERED DELIVERY INTELLIGENCE
            </div>
            <h1>Every delivery.<br/>
              <em>Deeper intelligence.</em>
            </h1>
            <p>
              Automated wicket-delivery localization,
              ball tracking and evidence-based
              cricket video analysis.
            </p>
          </div>

          <div className="hero-actions">

            <button
              onClick={() => void initialize()}
              disabled={busy || processing}
            >
              <RefreshCw size={16}/>
              Refresh
            </button>

            {analysis && (
              <a
                className="primary"
                href={api.export(resultJob)}
              >
                <Download size={16}/>
                Export analysis
              </a>
            )}

          </div>
        </div>

        {error && (
          <div className="warning">
            <AlertCircle size={20}/>
            <span>{error}</span>
            <button onClick={() => setError('')}>
              Dismiss
            </button>
          </div>
        )}

        <BenchmarkDemo />

        <section id="upload" className="panel">

          <div className="section-heading">
            <div>
              <div className="eyebrow">
                LIVE ANALYSIS
              </div>
              <h2>Analyze a cricket video</h2>
            </div>
            <UploadCloud size={24}/>
          </div>

          <div className="cv-runtime-strip">
            <span>Available processing device: <strong>{capabilities?.processing_device ?? 'Checking / unavailable'}</strong></span>
            <span>Progress: actual reported stages, not estimated percentages</span>
            {capabilities?.public_max_duration_seconds != null && <span>Public duration limit: {capabilities.public_max_duration_seconds / 60} min</span>}
            <span>Short clips recommended for live CPU demos.</span>
          </div>
          <div
            className={
              dragging
                ? 'upload-zone dragging'
                : 'upload-zone'
            }
            onDragOver={e => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => {
              e.preventDefault();
              setDragging(false);
              if (!busy && !processing) {
                chooseFile(e.dataTransfer.files[0]);
              }
            }}
          >

            <UploadCloud size={38}/>

            <strong>
              {file ? file.name : 'Drop an MP4 video'}
            </strong>

            <span>
              {file
                ? `${(file.size / 1024**2).toFixed(2)} MiB`
                : capabilities
                  ? `Maximum ${
                    capabilities.maximum_upload_bytes
                    / 1024**2
                  } MiB · MP4`
                  : 'Connect to backend for upload limits'}
            </span>

            <input
              ref={inputRef}
              type="file"
              accept=".mp4,video/mp4"
              hidden
              onChange={e =>
                chooseFile(e.target.files?.[0])
              }
            />

            <div className="button-row">
              <button
                disabled={busy || processing}
                onClick={() => inputRef.current?.click()}
              >
                Browse video
              </button>

              <button
                className="primary"
                disabled={
                  !file
                  || busy
                  || processing
                  || !capabilities?.live_analysis_enabled
                }
                onClick={() => void submit()}
              >
                <Activity size={17}/>
                {busy
                  ? 'Uploading…'
                  : processing
                    ? 'Processing…'
                    : 'Start AI analysis'}
              </button>
            </div>

          </div>

          {job && (
            <div className="job-status">
              <Activity size={19}/>
              <div>
                <strong>Job: {job.status}</strong>
                <p>
                  {job.current_stage
                    || (job.status === 'completed' ? 'Analysis completed' : 'Awaiting processing-stage update')}
                  {job.processing_device && ` · Inference: ${job.processing_device}`}
                </p>
                <small>{job.job_id}</small>
              </div>
              {processing && <i className="pulse"/>}
            </div>
          )}

          <p className="fine-print">
            Supported broadcast footage must contain
            readable scoreboards and suitable delivery views.
            Results depend on video quality and model coverage.
          </p>

        </section>

        {analysis ? (
          <>

            <div className="data-source">
              <Database size={17}/>
              <strong>
                {resultJob
                  ? 'Live analysis results'
                  : 'Precomputed saved analysis (not live inference)'}
              </strong>
              <span>
                {analysis.source.video || 'Source video'}
              </span>
              <span>
                {analysis.analysis_status
                  || 'Analysis loaded'}
                {analysis.advanced_engine?.device && ` · Advanced tracking: ${analysis.advanced_engine.device}`}
              </span>
            </div>

            <div className="metrics">
              <Metric
                name="Localized deliveries"
                value={fmt(summary?.localized_deliveries)}
                detail="Detected delivery windows"
              />
              <Metric
                name="Ball observations"
                value={fmt(summary?.advanced_observations)}
                detail="Advanced tracking"
              />
              <Metric
                name="Trajectory candidates"
                value={fmt(summary?.advanced_trajectories)}
                detail="Recovered trajectories"
              />
              <Metric
                name="Provisional bounces"
                value={fmt(
                  summary?.advanced_provisional_bounces
                )}
                detail="Physical contact not assumed"
              />
            </div>

            <div className="analysis-grid" id="video-lab">

              <VideoLab
                key={resultJob || analysis.source.sha256 || 'saved'}
                analysis={analysis}
                event={event}
                jobId={resultJob}
              />

              <section className="panel">

                <div className="eyebrow">
                  EVENT EXPLORER
                </div>

                <h2>Deliveries</h2>

                <div className="delivery-list">

                  {analysis.events.length === 0 && (
                    <p>No deliveries localized.</p>
                  )}

                  {analysis.events.map(e => (
                    <button
                      key={e.event_id}
                      className={
                        selected === e.event_id
                          ? 'delivery selected'
                          : 'delivery'
                      }
                      onClick={() => setSelected(e.event_id)}
                    >

                      <strong>{e.event_id}</strong>

                      <small>
                        {e.localization.start_seconds.toFixed(2)}
                        {' – '}
                        {e.localization.end_seconds.toFixed(2)} s
                      </small>

                      <span>
                        {e.advanced?.status
                          || 'Tracking unavailable'}
                      </span>

                    </button>
                  ))}

                </div>

                {event && (
                  <div className="event-detail">
                    <h3>{event.event_id} details</h3>

                    <p>
                      {event.advanced?.status
                        || 'No advanced status'}
                    </p>

                    <dl>
                      <dt>Observations</dt>
                      <dd>{points.length}</dd>
                      <dt>Provisional bounces</dt>
                      <dd>{bounces.length}</dd>
                      <dt>Rejected candidates</dt>
                      <dd>{rejected.length}</dd>
                      <dt>Physical contact</dt>
                      <dd>
                        {event.advanced?.physical_contact_verified
                          ? 'Reported verified'
                          : 'Not verified'}
                      </dd>
                    </dl>

                    {rejected.length > 0 && (
                      <details>
                        <summary>
                          Review rejected candidates
                        </summary>

                        {rejected.map((b, i) => (
                          <p key={i}>
                            Frame {b.candidate_frame}:
                            {' '}
                            {b.rejection_reasons?.join('; ')
                              || 'Reason unavailable'}
                          </p>
                        ))}

                      </details>
                    )}

                  </div>
                )}

              </section>

            </div>

            <div className="analysis-grid">

              <section
                className="panel"
                id="tracking"
              >
                <div className="eyebrow">
                  TRACKING PERFORMANCE
                </div>

                <h2>Legacy vs advanced observations</h2>

                <div className="chart">

                  <ResponsiveContainer
                    width="100%"
                    height="100%"
                  >

                    <BarChart data={chartData}>

                      <CartesianGrid
                        stroke="#233244"
                        strokeDasharray="3 3"
                      />

                      <XAxis
                        dataKey="name"
                        stroke="#91a1b8"
                      />

                      <YAxis
                        stroke="#91a1b8"
                        allowDecimals={false}
                      />

                      <Tooltip
                        contentStyle={{
                          background: '#152234',
                          border: '1px solid #2b3b50',
                          color: '#e7edf5'
                        }}
                      />

                      <Bar
                        dataKey="Legacy"
                        fill="#64748b"
                        radius={[4, 4, 0, 0]}
                      />

                      <Bar
                        dataKey="Advanced"
                        fill="#45dcb0"
                        radius={[4, 4, 0, 0]}
                      />

                    </BarChart>

                  </ResponsiveContainer>

                </div>

                <p className="fine-print">
                  Observation counts measure tracking
                  coverage, not independently verified
                  ball-tracking accuracy.
                </p>

              </section>

              <section className="panel" id="pitch">

                <div className="eyebrow">
                  GEOMETRY INTELLIGENCE
                </div>

                <>
<AdvancedAnalytics analysis={analysis} selected={selected} jobId={resultJob}/>
<PitchTrajectory analysis={analysis} selected={selected} jobId={resultJob}/>
</>
<PitchAnalytics analysis={analysis} jobId={resultJob}/>
<h2>Advanced engine geometry status</h2>

                <div className="geometry-state">
                  <Target size={40}/>

                  <strong>
                    {analysis.validation?.advanced_geometry_available
                      ? 'Geometry reported available'
                      : 'Calibrated geometry unavailable'}
                  </strong>

                  <p>
                    Real-world pitch coordinates require
                    camera and pitch calibration.
                    Provisional image-space bounces
                    are not physical pitch measurements.
                  </p>

                  <span>
                    Advanced pitch visualization
                    remains a separate development stage.
                  </span>
                </div>

              </section>

            </div>

            <section className="panel" id="validation">

              <div className="section-heading">
                <div>
                  <div className="eyebrow">
                    SCIENTIFIC INTEGRITY
                  </div>
                  <h2>Validation and reliability</h2>
                </div>
                <ShieldCheck size={25}/>
              </div>

              <div className="validation-grid">

                {[
                  [
                    'Physical bounce accuracy',
                    analysis.validation?.physical_bounce_accuracy_verified
                  ],
                  [
                    'Independent accuracy',
                    analysis.validation?.independent_accuracy_verified
                  ],
                  [
                    'Calibrated geometry',
                    analysis.validation?.advanced_geometry_available
                  ],
                  [
                    'Production approval',
                    analysis.validation?.production_approved
                  ]
                ].map(([label, passed]) => (
                  <div
                    key={String(label)}
                    className="validation-item"
                  >
                    <span>{String(label)}</span>
                    <strong className={
                      passed === true
                        ? 'green'
                        : 'amber'
                    }>
                      {passed === true
                        ? 'Reported verified'
                        : 'Not verified'}
                    </strong>
                  </div>
                ))}

              </div>

              <p className="fine-print">
                Processing duration:
                {' '}
                {typeof summary?.processing_seconds === 'number'
                  ? `${summary.processing_seconds.toFixed(2)} seconds`
                  : 'Unavailable'}
              </p>

            </section>

          </>
        ) : (
          <section className="panel empty-state">
            <Database size={36}/>
            <h2>No analysis loaded</h2>
            <p>
              Connect to the backend or process
              a supported cricket video.
            </p>
          </section>
        )}

        <footer>
          CricketVision AI · Research analytics platform
          · V2.0 RC2
        </footer>

      </main>

    </div>
  );
}
