
import { useEffect, useState } from 'react';
import { Download, Crosshair } from 'lucide-react';
import type { Analysis } from './types';
import ImageBounceHeatmap from './ImageBounceHeatmap';
import AssistedPitchHeatmap from './AssistedPitchHeatmap';
import { ReferencePitchMap } from './ProfessionalPitchMap';

type Position = {
  event_id: string;
  frame_index: number;
  lateral_m: number;
  distance_m: number;
  accepted_references: number;
  camera_consistent_references: number;
};

type Result = {
  status: string;
  positions?: Position[];
  reason?: string;
  source_sha256?: string;
  calibration_cases?: number;
  advanced_candidate_deliveries?: number;
  heatmap_available?: boolean;
  diagnostics?: {event_id: string; bounce_frame?: number; accepted_references: number; reason: string}[];
};


export default function PitchAnalytics({
  analysis,
  jobId
}: {
  analysis: Analysis;
  jobId?: string;
}) {

  const sha = analysis.source.sha256 ?? '';

  const key = jobId ?? 'saved';

  const [result, setResult] = useState<Result>({
    status: 'loading'
  });

  const [retry, setRetry] = useState(0);

  useEffect(() => {

    let cancelled = false;

    let timer: ReturnType<typeof setTimeout>;

    const url = '/analytics/pitch/' +
      encodeURIComponent(key) +
      '?sha256=' + encodeURIComponent(sha);

    setResult({status: 'loading'});

    async function update(start: boolean) {

      try {

        let response = await fetch(url, {
          cache: 'no-store'
        });

        if (!response.ok) {

          throw new Error('Pitch service unavailable');
        }

        let data: Result = await response.json();

        if (
          data.status === 'idle' ||
          (start && data.status === 'failed')
        ) {

          response = await fetch(url, {method: 'POST'});

          if (response.status === 409) {

            if (!cancelled) {

              setResult({status: 'queued'});

              timer = setTimeout(
                () => void update(false), 2500
              );
            }

            return;
          }

          if (!response.ok) {

            throw new Error('Calibration request failed');
          }

          data = await response.json();
        }

        if (cancelled) return;

        setResult(data);

        if (
          data.status === 'queued' ||
          data.status === 'running'
        ) {

          timer = setTimeout(
            () => void update(false), 2000
          );
        }

      } catch {

        if (!cancelled) {

          setResult({
            status: 'failed',
            reason: 'Pitch calibration service unavailable'
          });
        }
      }
    }

    void update(true);

    return () => {

      cancelled = true;

      clearTimeout(timer);
    };

  }, [key, sha, retry]);

  const positions =
    result.source_sha256 === sha
      ? result.positions ?? []
      : [];

  const ready = result.status === 'completed' && result.source_sha256 === sha;
  const heatmapReady = ready && result.heatmap_available === true && positions.length >= 2;

  const x = (metres: number) =>
    100 + (metres + 1.52) / 3.04 * 100;

  const y = (metres: number) =>
    30 + metres / 20.12 * 340;

  const bins = Array.from({length: 160}, () => 0);

  for (const p of positions) {

    const col = Math.max(
      0, Math.min(
        7, Math.floor((p.lateral_m + 1.52) / 3.04 * 8)
      )
    );

    const row = Math.max(
      0, Math.min(
        19, Math.floor(p.distance_m / 20.12 * 20)
      )
    );

    bins[row * 8 + col]++;
  }

  const maximum = Math.max(1, ...bins);

  function pitchBase() {

    return <>
      <rect width="300" height="400" rx="12" fill="#123b2e"/>
      <rect x="100" y="30" width="100" height="340"
        fill="#b9a17c" stroke="white" strokeWidth="1.5"/>

      {[0, 1.22, 18.90, 20.12].map(d =>
        <line key={d} x1="100" x2="200"
          y1={y(d)} y2={y(d)} stroke="white"/>
      )}

      {[2, 5, 8].map(d =>
        <line key={d} x1="100" x2="200"
          y1={y(d)} y2={y(d)}
          stroke="white" strokeDasharray="4 3"/>
      )}

      {[0, 5, 10, 15, 20].map(d =>
        <text key={d} x="92" y={y(d) + 4}
          textAnchor="end" fill="#e0eee7" fontSize="10">
          {d} m
        </text>
      )}

      <text x="150" y="19" textAnchor="middle"
        fill="white" fontSize="10">Batting end*</text>

      <text x="150" y="386" textAnchor="middle"
        fill="white" fontSize="10">Bowling end*</text>
    </>;
  }

  function downloadCoordinates() {

    const columns = [
      'delivery_id', 'frame', 'lateral_m',
      'distance_m', 'accepted_references',
      'camera_consistent_references',
      'calibration_verified',
      'ground_contact_verified',
      'coordinate_system',
      'tracking_source',
      'source_sha256'
    ];

    const rows = positions.map(p => [
      p.event_id, p.frame_index, p.lateral_m,
      p.distance_m, p.accepted_references,
      p.camera_consistent_references,
      false, false,
      'conditional_ground_plane_metres',
      'legacy_bounce_review', sha
    ]);

    function cell(value: unknown) {

      let text = String(value ?? '');

      if (
        typeof value === 'string' &&
        /^[\s]*[=+\-@]/.test(text)
      ) {

        text = "'" + text;
      }

      return '"' + text.replace(/"/g, '""') + '"';
    }

    const csv = [columns, ...rows]
      .map(row => row.map(cell).join(','))
      .join('\r\n');

    const url = URL.createObjectURL(
      new Blob(
        ['\uFEFF' + csv],
        {type: 'text/csv;charset=utf-8'}
      )
    );

    const link = document.createElement('a');

    link.href = url;

    link.download =
      'CricketVision_' + sha.slice(0, 12) +
      '_conditional_pitch_coordinates.csv';

    link.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <div className="advanced-analytics">

      <div className="aa-heading">

        <div>
          <span className="aa-eyebrow">
            ADAPTIVE GEOMETRY
          </span>

          <h2>
            <Crosshair size={20}/> Pitch Intelligence
          </h2>
        </div>

        <button
          disabled={!ready || positions.length === 0}
          onClick={downloadCoordinates}
        >
          <Download size={15}/> Pitch coordinates CSV
        </button>

      </div>

      <div className="aa-card">

        <strong>Calibration: {result.status}</strong>

        {(!ready || result.reason) && (
          <p>{result.reason ?? 'Recovering conditional pitch coordinates.'}</p>
        )}
        {ready && <p>Calibration cases: {result.calibration_cases ?? '—'} · Advanced candidate deliveries: {result.advanced_candidate_deliveries ?? '—'} · Heatmap: {heatmapReady ? 'Available (conditional)' : 'Unavailable'}</p>}
        {ready && result.diagnostics?.map((item,index) => <p key={`${item.event_id}-${index}`} className="fine-print">{item.event_id} · {item.reason} · {item.accepted_references} accepted references</p>)}

        {result.status === 'failed' && (
          <button onClick={() => setRetry(n => n + 1)}>
            Retry calibration
          </button>
        )}

        <p>
          {positions.length} mapped deliveries.
          Physical calibration and ground contact
          have not been independently verified.
        </p>

      </div>

      <div className="cv-pitch-grid">

        <div className="aa-card">

          <h3>Conditional pitch map</h3>

          <svg viewBox="0 0 300 400"
            className="cv-pitch-svg">

            {pitchBase()}

            {positions.map(p => (
              <g key={p.event_id}>
                <circle
                  cx={x(p.lateral_m)}
                  cy={y(p.distance_m)}
                  r="6"
                  fill="#fbbf24"
                  stroke="white"
                  strokeWidth="1.5"
                >
                  <title>
                    {p.event_id} |
                    {' '}{p.lateral_m.toFixed(3)} m lateral |
                    {' '}{p.distance_m.toFixed(3)} m distance
                  </title>
                </circle>
              </g>
            ))}

          </svg>

          <p>
            {positions.length
              ? 'Conditional legacy bounce locations.'
              : 'No eligible mapped bounce locations.'}
          </p>

        </div>

        <div className="aa-card">

          <h3>Conditional physical bowling heatmap</h3>

          <svg viewBox="0 0 300 400"
            className="cv-pitch-svg">

            {pitchBase()}

            {heatmapReady &&
              bins.map((count, index) =>

                count > 0 ? (
                  <rect
                    key={index}
                    x={100 + index % 8 * 12.5}
                    y={30 + Math.floor(index / 8) * 17}
                    width="12.5"
                    height="17"
                    fill={
                      count / maximum > 0.75
                        ? '#ef4444'
                        : '#fbbf24'
                    }
                    fillOpacity={0.75}
                  >
                    <title>
                      {count} mapped candidate(s)
                    </title>
                  </rect>
                ) : null
              )
            }

            {!heatmapReady && (
              <>
                <rect x="49" y="172" width="202"
                  height="54" rx="6" fill="#10202c"/>
                <text x="150" y="193"
                  textAnchor="middle"
                  fill="white" fontSize="11">
                  Insufficient mapped samples
                </text>
                <text x="150" y="211"
                  textAnchor="middle"
                  fill="#a9bdca" fontSize="10">
                  At least 2 deliveries required
                </text>
              </>
            )}

          </svg>

          <p>
            Conditional bounce counts per pitch bin.
            No artificial density or smoothing.
            Small samples are not representative.
          </p>

        </div>

      </div>

      {positions.map(p => (

        <div className="aa-card" key={p.event_id}>

          <strong>{p.event_id} · Frame {p.frame_index}</strong>

          <p>
            Lateral: {p.lateral_m.toFixed(3)} m |
            Distance: {p.distance_m.toFixed(3)} m |
            Reference support: {p.accepted_references}
          </p>

          <p>
            Consistent camera diagnostics:
            {' '}{p.camera_consistent_references}
            /{p.accepted_references}.
            Conditional estimate only.
          </p>

        </div>
      ))}

      <ImageBounceHeatmap analysis={analysis}/>
      <ReferencePitchMap analysis={analysis}/>
      <AssistedPitchHeatmap key={`${key}-${sha}`} analysis={analysis} jobId={jobId}/>

      <p className="cv-pitch-note">
        *Far end assumed to be batting end.
        Mapping uses legacy bounce candidates,
        not reconstructed airborne ball trajectories.
      </p>

    </div>
  );
}
