import { useState } from 'react';
import { Play, Download } from 'lucide-react';
import { BounceHeatmap } from './ImageBounceHeatmap';
import { ReferencePitchMap } from './ProfessionalPitchMap';
const deliveries = [
  ['I1_W02',20,1], ['I1_W05',16,1], ['I1_W06',12,0], ['I1_W07',28,2],
  ['I2_W02',11,0], ['I2_W03',15,1], ['I2_W05',8,0], ['I2_W06',22,1]
] as const;
export default function BenchmarkDemo({navigationFallback = false}: {navigationFallback?: boolean}) {
  const [open,setOpen] = useState(false);
  const visible = navigationFallback || open;
  function download() {
    const csv = ['delivery_id,observations,provisional_candidates', ...deliveries.map(row=>row.join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a'); link.href=url; link.download='CricketVision_precomputed_benchmark_summary.csv'; link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  return <section className="panel cv-demo" id="demo">
    <div className="section-heading"><div><div className="eyebrow green">PRECOMPUTED BENCHMARK · NO LIVE INFERENCE</div><h2>Instant Demo</h2></div><Play size={24}/></div>
    <p>Explore the genuine five-minute CPU benchmark immediately, or upload your own supported cricket video below.</p>
    <div className="button-row">{navigationFallback ? <a className="primary" href="#tracking">Explore benchmark</a> : <button className="primary" onClick={()=>setOpen(v=>!v)} aria-expanded={visible}>{open?'Hide benchmark':'Explore benchmark'}</button>}<a href="#upload">Run live analysis →</a></div>
    {visible && <>
      <div id={navigationFallback ? 'tracking' : 'demo-tracking'} className="cv-nav-destination">
      <div className="cv-quality-grid"><div><strong>300 s</strong><small>Input video</small></div><div><strong>8 / 8</strong><small>Localized / tracked deliveries</small></div><div><strong>132</strong><small>Observations</small></div><div><strong>46m 11s</strong><small>CPU wall time</small></div></div>
      <h3>Observed trajectory counts</h3>
      {deliveries.map(([id,count,bounces])=><div className="cv-demo-row" key={id}><span>{id}</span><div className="cv-demo-track"><i style={{width:`${count/28*100}%`}}/></div><strong>{count}</strong><small>{bounces} candidate{bounces===1?'':'s'}</small></div>)}
      <p>Six provisional bounce candidates across five deliveries. No independently verified physical pitch positions. Two conditional reference projections are shown separately. Counts are not independent accuracy measurements.</p>
      </div>
      <div id={navigationFallback ? 'pitch' : 'demo-pitch'} className="cv-nav-destination">
      <h3>Pitch Intelligence — benchmark heatmaps</h3>
      {/* Aggregate counts from the five selected candidate coordinates in the verified 300-second run. */}
      <BounceHeatmap benchmark count={5} bins={[{col:6,row:4,count:1},{col:7,row:4,count:3},{col:7,row:5,count:1}]}/>
      <ReferencePitchMap/>
      </div>
      <div id={navigationFallback ? 'exports' : 'demo-exports'} className="cv-nav-destination">
      <h3>Export Center — benchmark</h3>
      <button onClick={download}><Download size={16}/> Benchmark summary CSV</button>
      <p>Use the pitch SVG and evidence downloads above for the conditional reference projections. Full video-level reports require an accessible completed analysis.</p>
      </div>
      <p className="fine-print">This public-safe summary contains no source footage, private results files or simulated tracking. Full video-level analysis and PDF, XLSX and ZIP reports are available through the live upload workflow; existing private results remain private.</p>
    </>}
  </section>;
}
