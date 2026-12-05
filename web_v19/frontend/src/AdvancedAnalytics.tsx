
import { useRef, useState } from 'react';
import { consecutive } from './trajectoryQuality';
import { Download, Target, Activity } from 'lucide-react';

type Point = {
  frame: number;
  time: number;
  x: number;
  y: number;
  confidence?: number;
  origin?: string;
};

type Bounce = {
  candidate_frame?: number;
  timestamp?: number;
  x?: number;
  y?: number;
  score?: number;
  mean_confidence?: number;
  physical_contact_verified?: boolean;
  rejection_reasons?: string[];
};

type Delivery = {
  event_id: string;
  localization?: {
    start_seconds?: number;
    end_seconds?: number;
  };
  advanced?: {
    observations?: number;
    status?: string;
    trajectory?: Point[];
    provisional_bounces?: Bounce[];
    rejected_bounces?: Bounce[];
    physical_contact_verified?: boolean;
  };
};

type Dataset = {
  source: {
    width: number;
    height: number;
    fps: number;
    sha256?: string;
  };
  events: Delivery[];
};

function saveFile(
  content: string,
  filename: string,
  mime: string
) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvCell(value: unknown): string {
  let text = value == null ? '' :
    typeof value === 'object'
      ? JSON.stringify(value)
      : String(value);

  // Prevent spreadsheet formula execution from text.
  if (
    typeof value === 'string' &&
    /^[\s]*[=+\-@]/.test(text)
  ) {
    text = "'" + text;
  }

  return '"' + text.replace(/"/g, '""') + '"';
}

function saveCsv(
  columns: string[],
  rows: unknown[][],
  filename: string
) {
  const text = [columns, ...rows]
    .map(row => row.map(csvCell).join(','))
    .join('\r\n');

  saveFile(
    '\uFEFF' + text,
    filename,
    'text/csv;charset=utf-8'
  );
}

function saveSvg(
  svg: SVGSVGElement | null,
  filename: string
) {
  if (!svg) return;

  const clone = svg.cloneNode(true) as SVGSVGElement;

  clone.setAttribute(
    'xmlns',
    'http://www.w3.org/2000/svg'
  );

  saveFile(
    new XMLSerializer().serializeToString(clone),
    filename,
    'image/svg+xml'
  );
}

function validPoint(
  point: {x?: number; y?: number},
  width: number,
  height: number
) {
  return (
    typeof point.x === 'number' &&
    typeof point.y === 'number' &&
    Number.isFinite(point.x) &&
    Number.isFinite(point.y) &&
    point.x >= 0 &&
    point.x <= width &&
    point.y >= 0 &&
    point.y <= height
  );
}

export default function AdvancedAnalytics({
  analysis,
  selected,
  jobId
}: {
  analysis: unknown;
  selected: string;
  jobId?: string;
}) {

  const data = analysis as Dataset;

  const [all, setAll] = useState(false);

  const trajectoryRef = useRef<SVGSVGElement>(null);
  const bounceRef = useRef<SVGSVGElement>(null);

  const width = Number(data.source.width);
  const height = Number(data.source.height);
  const fps = Number(data.source.fps);

  const events = data.events ?? [];

  const event = events.find(
    item => item.event_id === selected
  ) ?? events[0];

  const visible = all
    ? events
    : event ? [event] : [];

  const prefix = 'CricketVision_' +
    (data.source.sha256 ?? 'analysis').slice(0, 12);

  const colors = [
    '#54e5b5', '#60a5fa', '#c084fc',
    '#fb923c', '#f472b6'
  ];

  const geometryValid = (
    Number.isFinite(width) &&
    Number.isFinite(height) &&
    width > 0 &&
    height > 0
  );

  const trajectories = visible.map((delivery, i) => {

    const points = (
      delivery.advanced?.trajectory ?? []
    ).filter(point =>
      validPoint(point, width, height) &&
      Number.isFinite(point.time)
    ).sort((a, b) => a.time - b.time);

    const segments: Point[][] = [];

    for (const point of points) {

      const segment = segments[segments.length - 1];
      const last = segment?.[segment.length - 1];

      if (
        !segment ||
        !last ||
        !consecutive(last, point)
      ) {
        segments.push([point]);
      } else {
        segment.push(point);
      }
    }

    return {
      id: delivery.event_id,
      color: colors[i % colors.length],
      points,
      segments
    };
  });

  const candidates = visible.flatMap(delivery =>
    (delivery.advanced?.provisional_bounces ?? [])
      .filter(point => validPoint(point, width, height))
      .map(point => ({
        ...point,
        delivery: delivery.event_id
      }))
  );

  const totalPoints = events.reduce(
    (sum, delivery) =>
      sum + (delivery.advanced?.trajectory?.length ?? 0),
    0
  );

  const totalBounces = events.reduce(
    (sum, delivery) =>
      sum + (delivery.advanced?.provisional_bounces?.length ?? 0),
    0
  );

  function trajectoryCsv() {

    const rows = events.flatMap(delivery =>
      (delivery.advanced?.trajectory ?? []).map(point => [
        delivery.event_id,
        point.frame,
        point.time,
        point.x,
        point.y,
        point.confidence,
        point.origin,
        'source_image_pixels'
      ])
    );

    saveCsv([
      'delivery_id',
      'frame',
      'timestamp_seconds',
      'x_pixels',
      'y_pixels',
      'confidence',
      'tracking_origin',
      'coordinate_system'
    ], rows, prefix + '_trajectory_coordinates.csv');
  }

  function bounceCsv() {

    const rows = events.flatMap(delivery => {

      const advanced = delivery.advanced;

      return [
        ...(advanced?.provisional_bounces ?? [])
          .map(point => ({
            point, category: 'provisional'
          })),

        ...(advanced?.rejected_bounces ?? [])
          .map(point => ({
            point, category: 'rejected'
          }))
      ].map(({point, category}) => [
        delivery.event_id,
        category,
        point.candidate_frame,
        point.timestamp,
        point.x,
        point.y,
        point.score,
        point.mean_confidence,
        point.physical_contact_verified ?? false,
        'source_image_pixels',
        point.rejection_reasons ?? []
      ]);
    });

    saveCsv([
      'delivery_id',
      'candidate_type',
      'frame',
      'timestamp_seconds',
      'x_pixels',
      'y_pixels',
      'candidate_score',
      'mean_confidence',
      'physical_contact_verified',
      'coordinate_system',
      'rejection_reasons'
    ], rows, prefix + '_bounce_candidates.csv');
  }

  function deliveryCsv() {

    const rows = events.map(delivery => [
      delivery.event_id,
      delivery.localization?.start_seconds,
      delivery.localization?.end_seconds,
      delivery.advanced?.observations,
      delivery.advanced?.trajectory?.length ?? 0,
      delivery.advanced?.provisional_bounces?.length ?? 0,
      delivery.advanced?.status,
      delivery.advanced?.physical_contact_verified ?? false
    ]);

    saveCsv([
      'delivery_id',
      'start_seconds',
      'end_seconds',
      'advanced_observations',
      'trajectory_points',
      'provisional_bounces',
      'status',
      'physical_contact_verified'
    ], rows, prefix + '_delivery_summary.csv');
  }

  function backgroundGrid() {

    return <>
      <rect
        width={width}
        height={height}
        fill="#0a1621"
      />

      {Array.from({length: 9}, (_, i) => (
        <g key={i}>
          <line
            x1={width * i / 8}
            y1={0}
            x2={width * i / 8}
            y2={height}
            stroke="#263b4c"
            strokeWidth={1}
          />
          <line
            x1={0}
            y1={height * i / 8}
            x2={width}
            y2={height * i / 8}
            stroke="#263b4c"
            strokeWidth={1}
          />
        </g>
      ))}
    </>;
  }

  return (
    <div className="advanced-analytics">

      <div className="aa-heading">
        <div>
          <span className="aa-eyebrow">
            ADVANCED VISUAL ANALYTICS
          </span>
          <h2>Trajectory studio</h2>
        </div>

        <div className="aa-controls">
          <button
            className={!all ? 'aa-active' : ''}
            onClick={() => setAll(false)}
          >
            Selected delivery
          </button>

          <button
            className={all ? 'aa-active' : ''}
            onClick={() => setAll(true)}
          >
            All deliveries
          </button>
        </div>
      </div>

      <div className="aa-stat-grid">
        <div>
          <span>Deliveries</span>
          <strong>{events.length}</strong>
        </div>
        <div>
          <span>Tracking points</span>
          <strong>{totalPoints}</strong>
        </div>
        <div>
          <span>Provisional bounces</span>
          <strong>{totalBounces}</strong>
        </div>
      </div>

      <div className="aa-card">

        <div className="aa-heading">
          <h3>
            <Activity size={19}/> Observed trajectory
          </h3>
          <button
            disabled={!geometryValid}
            onClick={() =>
              saveSvg(
                trajectoryRef.current,
                prefix + '_trajectory.svg'
              )
            }
          >
            <Download size={15}/> SVG
          </button>
        </div>

        {geometryValid ? (
          <svg
            ref={trajectoryRef}
            viewBox={`0 0 ${width} ${height}`}
            className="aa-plot"
            role="img"
            aria-label="Observed image-space ball trajectories"
          >
            {backgroundGrid()}

            {trajectories.map(track => (
              <g key={track.id}>
                {track.segments.map((segment, i) => (
                  <polyline
                    key={i}
                    points={segment.map(
                      p => `${p.x},${p.y}`
                    ).join(' ')}
                    fill="none"
                    stroke={track.color}
                    strokeWidth={3}
                    strokeLinejoin="round"
                  />
                ))}

                {track.points.map((p, i) => (
                  <circle
                    key={i}
                    cx={p.x}
                    cy={p.y}
                    r={5}
                    fill={track.color}
                    stroke="white"
                    strokeWidth={0.7}
                  >
                    <title>
                      {track.id} | Frame {p.frame} |
                      {' '}{p.time.toFixed(3)}s
                      {' '}| X {p.x.toFixed(2)}
                      {' '}| Y {p.y.toFixed(2)}
                    </title>
                  </circle>
                ))}
              </g>
            ))}

            <text
              x={18}
              y={32}
              fill="#cbd5e1"
              fontSize={18}
            >
              SOURCE IMAGE SPACE · PIXELS
            </text>
          </svg>
        ) : <p>Source geometry unavailable.</p>}

        <div className="aa-legend">
          {trajectories.map(track => (
            <span key={track.id}>
              <i style={{background: track.color}}/>
              {track.id} · {track.points.length} points
            </span>
          ))}
        </div>

        <p>
          Original image coordinates.
          Gaps in observations are not interpolated.
          This is not a reconstructed physical trajectory.
          Combined deliveries may contain different
          camera perspectives.
        </p>

        {!trajectories.some(t => t.points.length) && (
          <p>No valid trajectory observations available.</p>
        )}

      </div>

      <div className="aa-card">

        <div className="aa-heading">
          <h3>
            <Target size={19}/> Bounce candidate map
          </h3>
          <button
            disabled={!geometryValid}
            onClick={() =>
              saveSvg(
                bounceRef.current,
                prefix + '_bounce_candidates.svg'
              )
            }
          >
            <Download size={15}/> SVG
          </button>
        </div>

        {geometryValid ? (
          <svg
            ref={bounceRef}
            viewBox={`0 0 ${width} ${height}`}
            className="aa-plot"
            role="img"
            aria-label="Provisional image-space bounce locations"
          >

            {backgroundGrid()}

            {candidates.map((point, i) => (
              <g key={i}>
                <circle
                  cx={point.x}
                  cy={point.y}
                  r={12}
                  fill="#fbbf24"
                  fillOpacity={0.16}
                  stroke="#fbbf24"
                  strokeWidth={3}
                >
                  <title>
                    {point.delivery} |
                    Frame {point.candidate_frame}
                    {' '}| Candidate score {point.score}
                  </title>
                </circle>
                <circle
                  cx={point.x}
                  cy={point.y}
                  r={3}
                  fill="#fbbf24"
                />
              </g>
            ))}

            <text
              x={18}
              y={32}
              fill="#fbbf24"
              fontSize={18}
            >
              PROVISIONAL IMAGE-SPACE LOCATIONS
            </text>

          </svg>
        ) : <p>Source geometry unavailable.</p>}

        <p>
          {candidates.length} provisional candidates.
          Physical landing locations require
          validated pitch calibration.
        </p>

      </div>

      <div className="aa-card" id="exports">

        <span className="aa-eyebrow">
          DOWNLOADABLE ANALYTICAL DATA
        </span>

        <h2>Export Center</h2>

        <p>
          Reports are generated from the currently
          loaded analysis, including newly uploaded videos.
        </p>

        
<div className="aa-export-grid">

  {[
    ['pdf', 'Professional analytical report · PDF'],
    ['xlsx', 'Complete coordinates workbook · Excel'],
    ['zip', 'Complete analytical package · ZIP']
  ].map(([format, label]) => (
    <a
      key={format}
      className="cv-report-link"
      href={
        '/reports/' +
        encodeURIComponent(jobId ?? 'saved') +
        '/' + format +
        '?sha256=' +
        encodeURIComponent(data.source.sha256 ?? '')
      }
    >
      <Download size={18}/> {label}
    </a>
  ))}


          <button onClick={trajectoryCsv}>
            <Download size={18}/>
            Trajectory coordinates · CSV
          </button>

          <button onClick={bounceCsv}>
            <Download size={18}/>
            Bounce candidates · CSV
          </button>

          <button onClick={deliveryCsv}>
            <Download size={18}/>
            Delivery summary · CSV
          </button>

          <button onClick={() =>
            saveFile(
              JSON.stringify(analysis, null, 2),
              prefix + '_complete_analysis.json',
              'application/json'
            )
          }>
            <Download size={18}/>
            Complete analysis · JSON
          </button>

        </div>

      </div>

    </div>
  );
}
