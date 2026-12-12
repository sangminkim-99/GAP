"""Generate Square transport bridges from admitted contact endpoints only."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import h5py
import numpy as np
from gap.point_geometry import make_transport, encode_observation


def read_raw(demo, a, b):
    return np.concatenate([demo['obs/'+k][a:b] for k in
                           ['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']], axis=-1)


def generate(dataset, manifest, destination):
    m = json.loads(Path(manifest).read_text())
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError('Synthetic dataset already exists; refusing overwrite')
    arrays, accepted, rejected, examples = {}, [], {}, []
    with h5py.File(dataset) as f:
        peg = ET.fromstring(f['data/demo_0'].attrs['model_file']).find(".//body[@name='peg1']")
        goal = list(map(float, peg.attrib['pos'].split()))
        if not np.allclose(goal, [.23, .1, .85]):
            raise ValueError('Unexpected Square goal; explicitly configure geometry')
        for demo in m['pool']:
            if demo not in m['selected']['grasp'] or demo not in m['selected']['place']:
                continue
            # Keep already available genuine transport demonstrations as real.
            if demo in m['selected']['transport']:
                continue
            record = m['records'][demo]['segments']
            ga, gb = record['grasp']; pa, pb = record['place']
            # Only these slices of this trajectory are read. In particular,
            # [gb:pa] is never read or used to choose trajectory duration.
            d = f['data/'+demo]
            left_a = max(ga, gb-16)
            right_b = min(pb, pa+16)
            left, right = read_raw(d, left_a, gb), read_raw(d, pa, right_b)
            for variant, (speed, arc) in enumerate([(1., 0.), (1.25, .025)]):
                key = f'{demo}_v{variant}'
                try:
                    middle, actions, audit = make_transport(left[-1], right[0], speed_scale=speed, arc_height=arc)
                except ValueError as exc:
                    rejected[key] = str(exc)
                    continue
                i = len(accepted)
                # Replace the last contact frame's action with the first
                # synthetic command, avoiding a duplicated stale boundary.
                obs = np.concatenate([left[:-1], middle, right])
                act = np.concatenate([d['actions'][left_a:gb-1], actions, d['actions'][pa:right_b]])
                lo, hi = len(left)-1, len(left)-1+len(middle)
                arrays.update({f'obs_{i}': obs.astype(np.float32), f'action_{i}': act.astype(np.float32),
                               f'bridge_{i}': np.array([lo, hi], dtype=np.int64)})
                entry = dict(demo=demo, variant=variant, left_slice=[left_a,gb], right_slice=[pa,right_b],
                             bridge=[lo,hi], **audit)
                accepted.append(entry)
                if len(examples) < 6:
                    examples.append(dict(name=key, boundary=[lo,hi], obs=encode_observation(obs, goal).tolist(),
                                         eef=obs[:,14:17].tolist(), object=obs[:,:3].tolist()))
    arrays['count'] = np.array(len(accepted))
    if not accepted:
        raise ValueError('No compatible bridges')
    np.savez_compressed(destination, **arrays)
    audit = dict(dataset=str(Path(dataset).resolve()), manifest=str(Path(manifest).resolve()),
                 sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), goal_position=goal,
                 accepted=len(accepted), source_demos=len({x['demo'] for x in accepted}), rejected=rejected,
                 discarded_transport_read=False, simulated_rollout_validated=False,
                 pairing='same-demo contact endpoints; cross-demo composition is a separate future test',
                 max_attachment_error_m=.01, max_attachment_error_rad=.25, entries=accepted)
    destination.with_suffix('.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit, examples


def write_preview(path, examples):
    # Lightweight offline animation; no browser dependencies or external CDN.
    payload = json.dumps(examples, separators=(',', ':'))
    html = '''<!doctype html><meta charset="utf-8"><title>GAP synthetic transport</title>
<style>body{font:16px system-ui;background:#f4f6fa;color:#172538;max-width:1100px;margin:30px auto}canvas{background:white;border:1px solid #ccd5df;border-radius:12px;width:100%}select,input{margin:12px}code{font-size:14px}</style>
<h1>Square: contact → synthetic transport → contact</h1>
<p>Oracle 3D-point geometry preview. Blue = gripper, orange = object, green = goal. XY and XZ world projections below.</p>
<p>The middle interval uses contact endpoints and rigid attachment only. It has not been certified as collision-free or validated by simulator replay.</p>
<select id="demo"></select><span id="phase"></span><br><input id="frame" type="range" min="0" value="0" style="width:85%"><button id="play">Pause</button>
<canvas width="1060" height="480" id="c"></canvas><p id="info"></p>
<script>const data=__DATA__;let playing=true,t=0;const sel=document.getElementById('demo'),slider=document.getElementById('frame'),ctx=document.getElementById('c').getContext('2d');
for(let i=0;i<data.length;i++)sel.add(new Option(data[i].name,i));sel.onchange=()=>{t=0;draw()};slider.oninput=()=>{t=+slider.value;draw()};document.getElementById('play').onclick=()=>playing=!playing;
function draw(){const d=data[+sel.value];slider.max=d.eef.length-1;slider.value=t;let [a,b]=d.boundary;document.getElementById('phase').textContent=`frame ${t} / ${d.eef.length-1} — ${t<a?'recorded grasp':t<b?'SYNTHETIC TRANSPORT':'recorded place'}`;
ctx.clearRect(0,0,1060,480);function xy(p,dim,base){return[base+45+(p[0]+.4)*540,420-(dim===1?(p[1]+.3)*650:(p[2]-.78)*850)]}
for(let view=0;view<2;view++){let dim=view?2:1,base=view*530;ctx.fillStyle='#172538';ctx.font='18px system-ui';ctx.fillText(view?'XZ (side)':'XY (top)',base+25,30);
for(const [track,color]of[[d.eef,'#2563eb'],[d.object,'#e87918']]){for(let i=1;i<track.length;i++){ctx.strokeStyle=i>=a&&i<b?color:'#c7ced8';ctx.lineWidth=i>=a&&i<b?2.5:1.5;ctx.beginPath();ctx.moveTo(...xy(track[i-1],dim,base));ctx.lineTo(...xy(track[i],dim,base));ctx.stroke()}ctx.fillStyle=color;ctx.beginPath();ctx.arc(...xy(track[t],dim,base),6,0,Math.PI*2);ctx.fill()}
ctx.fillStyle='#19825b';ctx.beginPath();ctx.arc(...xy([.23,.1,.85],dim,base),6,0,Math.PI*2);ctx.fill()}
document.getElementById('info').textContent=`Synthetic interval [${a}, ${b}); ${b-a} steps at 20 Hz. Same-demo endpoints; no original transport interior.`}
setInterval(()=>{if(playing){t=(t+1)%data[+sel.value].eef.length;draw()}},50);draw();</script>'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html.replace('__DATA__',payload))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',required=True);ap.add_argument('--manifest',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--preview',required=True)
    a=ap.parse_args()
    audit,examples=generate(a.dataset,a.manifest,a.out)
    write_preview(Path(a.preview),examples)
    print(json.dumps({k:v for k,v in audit.items() if k!='entries'},indent=2))


if __name__=='__main__':
    main()
