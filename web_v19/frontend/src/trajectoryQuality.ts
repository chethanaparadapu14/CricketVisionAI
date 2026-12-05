type Observation = {frame: number; confidence?: number};
export const BEFORE = '#72ffd1';
export const AFTER = '#ffd166';
export const BOUNCE = '#ff8a63';
export function phaseColor(frame: number, bounce?: number | null): string {
  return typeof bounce === 'number' && Number.isFinite(bounce) && frame > bounce ? AFTER : BEFORE;
}
export function consecutive(a: Observation, b: Observation): boolean {
  return b.frame - a.frame === 1;
}
export function trackQuality(points: Observation[]) {
  const frames = [...new Set(points.map(p => p.frame).filter(Number.isInteger))].sort((a,b) => a-b);
  const span = frames.length ? frames[frames.length-1] - frames[0] + 1 : 0;
  const confidence = points.map(p=>p.confidence).filter((n): n is number => typeof n === 'number' && Number.isFinite(n) && n >= 0 && n <= 1);
  return {observed:frames.length, span, missing:span-frames.length,
    coverage:span ? 100*frames.length/span : 0,
    confidence:confidence.length ? confidence.reduce((a,b)=>a+b,0)/confidence.length : null};
}

// Display-only link between two real observations. No coordinates are inferred.
// This heuristic does not establish ball identity or camera continuity.
type SpatialObservation = Observation & {x:number; y:number; time:number};
export function shortGapLink(a: SpatialObservation, b: SpatialObservation,
  fps: number, width: number, height: number, bounceFrames: number[]): boolean {
  const gap = b.frame - a.frame;
  if (!Number.isInteger(a.frame) || !Number.isInteger(b.frame) ||
      ![fps,width,height,a.x,a.y,a.time,b.x,b.y,b.time].every(Number.isFinite) ||
      fps <= 0 || width <= 0 || height <= 0 || gap < 2 || gap > 3) return false;
  if ([a,b].some(p => p.x < 0 || p.x > width || p.y < 0 || p.y > height ||
      typeof p.confidence !== 'number' || !Number.isFinite(p.confidence) ||
      p.confidence < 0.35 || p.confidence > 1)) return false;
  if (Math.abs((b.time-a.time)*fps-gap) > 0.25 || b.time <= a.time) return false;
  if (bounceFrames.some(f => Number.isFinite(f) && f >= a.frame && f <= b.frame)) return false;
  return Math.hypot(b.x-a.x,b.y-a.y)/gap <= 0.05*Math.hypot(width,height);
}
