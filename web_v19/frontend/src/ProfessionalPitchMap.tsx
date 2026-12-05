import { useId, useRef, useState } from 'react';
import type { Analysis } from './types';
import { selectedSamples } from './ImageBounceHeatmap';
type Point = {event_id:string; frame:number; lateral_m:number; distance_m:number};
const sourceHash = "74fbf0843717f2570a759fbb138ff428d9c03a2235917972d7795e867346bf68";
const referenceRecords = [{"event_id":"I1_W02","frame":1291,"reference_frame":1276,"candidate_xy":[596.830078125,345.04888916015625],"reference_candidate_xy":[608.7292039539184,262.0613628230301],"lateral_m":-0.4115743041038513,"distance_m":5.274204254150391,"landmarks_reference_px":[[536,209],[753,207],[507,490],[780,488]],"landmarks_world_m":[[-1.3200000524520874,1.2200000286102295],[1.3200000524520874,1.2200000286102295],[-1.3200000524520874,18.899999618530273],[1.3200000524520874,18.899999618530273]],"check_reference_px":[[538,194],[751,193],[784,514]],"check_world_m":[[-1.3200000524520874,0.0],[1.3200000524520874,0.0],[1.3200000524520874,20.1200008392334]],"check_errors_px":[0.4756350132121421,1.3109364542577582,1.9857802484113445],"reference_to_target_matrix":[[1.3597721683790536,0.00010530458080256072,-230.93054775303145],[-0.00010530458080256072,1.3597721683790536,-11.230756440440631]],"camera_held_out_median_px":2.0627848991585784,"camera_held_out_matches":26,"camera_held_out_within_3px":21,"landmark_note":"Near-left popping intersection estimated from visible line segments."},{"event_id":"I2_W06","frame":7024,"reference_frame":7009,"candidate_xy":[563.9253540039062,423.9213562011719],"reference_candidate_xy":[586.641114052671,335.5186304221481],"lateral_m":-0.5208553075790405,"distance_m":9.019425392150879,"landmarks_reference_px":[[524,227],[742,224],[499,510],[772,507]],"landmarks_world_m":[[-1.3200000524520874,1.2200000286102295],[1.3200000524520874,1.2200000286102295],[-1.3200000524520874,18.899999618530273],[1.3200000524520874,18.899999618530273]],"check_reference_px":[[526,212],[741,211],[498,532],[777,530]],"check_world_m":[[-1.3200000524520874,0.0],[1.3200000524520874,0.0],[-1.3200000524520874,20.1200008392334],[1.3200000524520874,20.1200008392334]],"check_errors_px":[0.7476555110826598,2.458318730825493,3.119662474091779,3.0274529745025434],"reference_to_target_matrix":[[1.338440529953591,0.0013388114345277164,-221.70808576022196],[-0.0013388114345277164,1.338440529953591,-24.364975478893182]],"camera_held_out_median_px":1.1368495650998738,"camera_held_out_matches":5,"camera_held_out_within_3px":4,"landmark_note":"Approximate manually read line centers."}];
export function matchingBenchmark(analysis:Analysis) {
  if(analysis.source.sha256!==sourceHash||analysis.source.width!==1280||analysis.source.height!==720) return [];
  const samples=selectedSamples(analysis);
  return referenceRecords.filter(r=>samples.some(s=>s.event_id===r.event_id&&s.frame===r.frame&&Math.hypot(s.x-r.candidate_xy[0],s.y-r.candidate_xy[1])<0.01)&&analysis.events.find(e=>e.event_id===r.event_id)?.advanced?.provisional_bounces?.length===1);
}
export function ReferencePitchMap({analysis}:{analysis?:Analysis}) {
  const points=analysis?matchingBenchmark(analysis):referenceRecords;
  if(!points.length) return null;
  return <ProfessionalPitchMap points={points} title="Benchmark conditional on-pitch heatmap" note="Manually estimated reference creases + camera alignment. One partly obscured intersection estimated from visible line segments. Ground contact is unverified. Two accepted reference cases only; not a representative bowling distribution." evidence={{source_sha256:sourceHash,coordinate_system:'conditional_ground_plane_metres',physical_calibration_verified:false,ground_contact_verified:false,records:points}}/>;
}
export default function ProfessionalPitchMap({points,title,note,evidence}:{points:Point[];title:string;note:string;evidence?:unknown}) {
  const [mode,setMode]=useState<'hotspots'|'counts'>('hotspots');
  const [selection,setSelection]=useState('');
  const svg=useRef<SVGSVGElement>(null);
  const id=useId().replace(/[^a-zA-Z0-9_-]/g,'');
  const valid=points.filter(p=>Number.isFinite(p.lateral_m)&&Number.isFinite(p.distance_m)&&Math.abs(p.lateral_m)<=1.52&&p.distance_m>=0&&p.distance_m<=20.12);
  const shown=valid.filter(p=>!selection||p.event_id===selection);
  const bins=new Map<number,number>();
  for(const p of shown){const c=Math.min(7,Math.max(0,Math.floor((p.lateral_m+1.52)/3.04*8)));const r=Math.min(19,Math.max(0,Math.floor(p.distance_m/20.12*20)));const k=r*8+c;bins.set(k,(bins.get(k)||0)+1);}
  const x=(m:number)=>184+(m+1.52)/3.04*112;
  const y=(m:number)=>48+m/20.12*388;
  const max=Math.max(1,...bins.values());
  function download(content:Blob,name:string){const url=URL.createObjectURL(content);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function exportSVG(){if(!svg.current)return;download(new Blob([new XMLSerializer().serializeToString(svg.current)],{type:'image/svg+xml;charset=utf-8'}),'CricketVision_conditional_pitch.svg');}
  return <section className="aa-card" style={{marginTop:16}}>
    <h3>{title}</h3>
    <p><strong>{valid.length} conditional projected candidate{valid.length===1?'':'s'}</strong> · {shown.length} displayed · {bins.size} occupied count bins</p>
    <p className="fine-print">{note}</p>
    <div className="button-row"><button aria-pressed={mode==='hotspots'} onClick={()=>setMode('hotspots')}>Hotspot markers</button><button aria-pressed={mode==='counts'} onClick={()=>setMode('counts')}>Raw count bins</button><label>Delivery <select value={selection} onChange={e=>setSelection(e.target.value)}><option value="">All deliveries</option>{valid.map(p=><option key={p.event_id} value={p.event_id}>{p.event_id}</option>)}</select></label></div>
    <svg ref={svg} xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 514" role="img" aria-label="Conditional cricket pitch candidate distribution; not measured bounce locations" style={{display:'block',width:'100%',maxWidth:540,margin:'12px auto',fontFamily:'system-ui,sans-serif'}}>
      <defs><radialGradient id={id+'heat'}><stop offset="0%" stopColor="#dc2626"/><stop offset="38%" stopColor="#f97316"/><stop offset="70%" stopColor="#fde047" stopOpacity=".78"/><stop offset="100%" stopColor="#fde047" stopOpacity="0"/></radialGradient><clipPath id={id+'clip'}><rect x="184" y="48" width="112" height="388"/></clipPath></defs>
      <rect width="480" height="514" rx="12" fill="#101d28"/>
      <rect x="76" y="24" width="328" height="440" rx="8" fill="#234a32"/>
      {Array.from({length:11},(_,i)=><rect key={i} x="76" y={24+i*40} width="328" height="20" fill="#315f3b"/>)}
      <rect x="184" y="48" width="112" height="388" fill="#bca786" stroke="#e5d4ad"/>
      {[0,5,10,15,20.12].map(m=><g key={m}><line x1="184" x2="296" y1={y(m)} y2={y(m)} stroke="#f3e6c5" strokeDasharray="4 4" opacity=".7"/><text x="173" y={y(m)+4} textAnchor="end" fontSize="11" fill="#f3f4f6">{m===20.12?'20.12':m} m</text></g>)}
      {mode==='counts'&&valid.length>=2&&[...bins].map(([k,n])=><g key={k}><rect x={184+k%8*14} y={48+Math.floor(k/8)*19.4} width="14" height="19.4" fill={n>1&&n===max?'#ef4444':'#fde047'}/><text x={191+k%8*14} y={61+Math.floor(k/8)*19.4} fontSize="10" fontWeight="700" textAnchor="middle" fill="#18212a">{n}</text></g>)}
      <g clipPath={`url(#${id}clip)`}>{mode==='hotspots'&&valid.length>=2&&shown.map(p=><ellipse key={p.event_id} cx={x(p.lateral_m)} cy={y(p.distance_m)} rx="28" ry="27" fill={`url(#${id}heat)`}/>)}</g>
      {[0,1.22,18.90,20.12].map(m=><line key={m} x1="175" x2="305" y1={y(m)} y2={y(m)} stroke="#fff5dc" strokeWidth="1.8"/>)}
      {[0,20.12].map(m=><g key={m}>{[-3,0,3].map(k=><circle key={k} cx={240+k} cy={y(m)} r="1.6" fill="#fffae8" stroke="#5d4d37" strokeWidth=".5"/>)}</g>)}
      {shown.map(p=><g key={p.event_id}><circle cx={x(p.lateral_m)} cy={y(p.distance_m)} r="4.5" fill="#fff4db" stroke="#7f241c" strokeWidth="1.7"><title>{p.event_id}: approx. {p.distance_m.toFixed(2)} m, lateral {p.lateral_m.toFixed(2)} m</title></circle><line x1={x(p.lateral_m)+6} y1={y(p.distance_m)} x2="304" y2={y(p.distance_m)} stroke="#fff2c2" opacity=".65"/><text x="310" y={y(p.distance_m)-3} fontSize="11" fill="#fff">{p.event_id}</text><text x="310" y={y(p.distance_m)+11} fontSize="10" fill="#f6e7b6">~{p.distance_m.toFixed(1)} m</text></g>)}
      <text x="240" y="19" fill="#e8f2e8" textAnchor="middle" fontSize="11" fontWeight="700">BATTING END · assumed</text>
      <text x="240" y="457" fill="#e8f2e8" textAnchor="middle" fontSize="11" fontWeight="700">BOWLING END</text>
      {!valid.length&&<text x="240" y="242" fill="#fff" textAnchor="middle" fontSize="13">No eligible positions</text>}
      <text x="240" y="482" textAnchor="middle" fontSize="11" fill="#e8eef4">{mode==='hotspots'?'Fixed-size halos · not statistical density':'8 × 20 raw count bins · counts, not accuracy'}</text>
      <text x="240" y="498" textAnchor="middle" fontSize="10" fill="#d2dce4">Conditional only · contact unverified · schematic width</text>
    </svg>
    <p className="fine-print">Hotspot colors are fixed-size visual emphasis, not probability, uncertainty or measured density. Raw count mode displays actual projected candidate counts. At least two eligible positions are required for heat shading; markers are shown for individual candidates. The pitch width is enlarged schematically for readability. Distances depend on approximate landmarks and the ground-contact assumption.</p>
    <div className="button-row"><button disabled={!valid.length} onClick={exportSVG}>Download pitch SVG</button>{evidence!==undefined&&<button disabled={!valid.length} onClick={()=>download(new Blob([JSON.stringify(evidence,null,2)],{type:'application/json'}),'CricketVision_pitch_projection_evidence.json')}>Download projection evidence JSON</button>}</div>
  </section>;
}
