"""Build an offline visual reader for branches.csv."""

import json
from pathlib import Path

from analyze import read

page = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Last Tic / A ViZDoom experiment</title>
<style>
*{box-sizing:border-box}body{background:#111415;color:#f3f1e9;font:16px/1.55 Arial,sans-serif;margin:0}
main{width:min(1040px,92%);margin:0 auto;padding:32px 0 52px}
header,nav,.row,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header,footer,.mono,button,select,.cell,.label{font: bold 12px/1.4 'Courier New',monospace;letter-spacing:.07em;text-transform:uppercase}
header{padding-bottom:16px;border-bottom:1px solid #455052;color:#b1bdbf}
em{color:#ff764f;font-style:normal}h1{font:1000 clamp(62px,9.4vw,114px)/.92 Arial,sans-serif;letter-spacing:-.045em;margin:0}
.intro{display:grid;grid-template-columns:1fr 1fr;gap:28px;align-items:center;margin:36px 0}
p{margin:0;color:#bac5c5}strong{color:#f3f1e9}
section{background:#1b2022;padding:24px;border:1px solid #364044;border-radius:6px}
button,select{color:#fff;background:#262e30;border:1px solid #536166;padding:9px 12px;border-radius:4px;cursor:pointer}
button:hover,select:hover{background:#354245}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid white}
#scene{font-size:clamp(20px,3vw,30px);letter-spacing:-.04em;font-weight:700;margin:0}
.strip{display:grid;grid-template-columns:54px repeat(35,1fr);gap:3px;align-items:center;margin:6px 0}
.cell{height:46px;display:grid;place-content:center;color:#161819;border:0;border-radius:2px;font-size:15px;cursor:pointer}
.safe{background:#9be7c0}.late{background:#ffd384}.lost{background:#4b565b;color:white}.earlier{background:#ff815d}
.focus{outline:2px solid white;outline-offset:2px;z-index:1}
.label{color:#a8bbbe;font-size:11px;text-align:center;letter-spacing:0}
.key{display:flex;gap:20px;flex-wrap:wrap;font:13px Arial;margin:22px 0;color:#c3cbcc}
i{display:inline-block;height:10px;width:10px;border-radius:1px;margin-right:6px}
input{width:100%;accent-color:#ff815d;cursor:ew-resize;margin:0}
#when{display:grid;grid-template-columns:54px 1fr;align-items:center;margin:12px 0 24px}
.cards{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}
.card{padding:14px;border-top:1px solid #495759}b{display:block;font-size:clamp(19px,2.45vw,28px);line-height:1.2;letter-spacing:-.03em;margin-top:6px}
#story{margin-top:15px;min-height:3em}
h2{letter-spacing:-.035em;font-size:26px;line-height:1.1;margin:0 0 12px}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:40px;margin:34px 0}
footer{border-top:1px solid #435053;color:#afbcbe;padding-top:18px}
@media(max-width:700px){.intro,.notes{grid-template-columns:1fr;gap:20px}.intro{margin:25px 0}section{padding:14px}.strip{gap:2px;grid-template-columns:36px repeat(35,1fr)}.cell{height:34px;font-size:0}.focus{outline-offset:0}.key{gap:10px}.label,.mono{font-size:10px}.cards{gap:4px}.card{padding:10px 0}.card p{font-size:12px}#when{grid-template-columns:36px 1fr}.strip .label:nth-child(even){visibility:hidden}.strip .label:nth-child(2),.strip .label:last-child{visibility:visible}button,select{padding:8px;font-size:11px}}
</style></head><body><main>
<header><span><em>●</em> ViZDoom &nbsp;/&nbsp; Take Cover</span><span>256 deaths &nbsp;·&nbsp; 17,920 branches</span></header>
<div class="intro"><h1>LAST TIC<em>.</em></h1><p><strong>When was your last chance to dodge?</strong> An idle player dies. Rewind up to a second, then hold left or right. Each column shows what the engine did when we changed the timing by one tic, about 29 milliseconds.</p></div>
<section>
<nav><div id="scene"></div><div><button id="prev" aria-label="Previous seed">←</button> <select id="seeds" aria-label="Episode seed"></select> <button id="next" aria-label="Next seed">→</button></div></nav>
<div class="key"><span><i class="safe"></i>Alive a second later</span><span><i class="late"></i>Death delayed ≤ 1 s</span><span><i class="lost"></i>Same death time</span><span><i class="earlier"></i>Died sooner</span></div>
<div id="axis" class="strip"></div>
<div id="L" class="strip"></div><div id="R" class="strip"></div>
<div id="when"><span class="label">TICS</span><input id="slider" type="range" min="1" max="35" value="27" aria-label="Start time, from 35 tics early to 1 tic early"></div>
<div class="cards" aria-live="polite"><div class="card"><span class="mono">Start moving</span><b id="lead"></b><p id="ms"></p></div>
<div class="card"><span class="mono">← Hold left</span><b id="left"></b><p id="leftTime"></p></div>
<div class="card"><span class="mono">Hold right →</span><b id="right"></b><p id="rightTime"></p></div></div>
<p id="story"></p>
<div class="row"><span class="mono">Try a replay</span><div><button onclick="jump(122,9)">Timing trap</button> <button onclick="jump(0,5)">False rescue</button> <button onclick="jump(160,8)">Right dodge</button></div></div>
</section>
<div class="notes"><div><h2>Seven tics to live</h2><p>At 200 ms before death, <strong>164 of 256</strong> episodes had exactly one winning direction. In the other 92, both moves failed. At 800 ms, both moves worked every time. A score averaged over the whole second hides where the decision is hard.</p></div>
<div><h2>One frame goes a long way</h2><p>On fresh seeds with one winning direction, a linear model picked it <strong>164/170</strong> times from rest. With the player already strafing it got <strong>148/185</strong>. The model knew when to act. Can a model find that moment during play?</p></div></div>
<footer><span>Engine outcomes only &nbsp; / &nbsp; 35 tics per second</span><span>ViZDoom 1.3.4 &nbsp; / &nbsp; Seeds 000–255</span></footer>
</main>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id), seeds=el('seeds'), slider=el('slider');
for (const i in data) seeds.add(new Option('Seed '+i.padStart(3,'0'),i));
const kind=x=>x===36?'safe':x>0?'late':x===0?'lost':'earlier';
const outcome=x=>x===36?'Survived':x>0?'Delayed':x===0?'No change':'Died sooner';
function jump(i,n){seeds.value=i;slider.value=36-n;render()}
function render(){
 const i=+seeds.value,c=data[i],n=36-slider.value;
 el('scene').textContent='Idle death at tic '+c.death;
 el('lead').textContent=n+' tic'+(n===1?'':'s')+' early';
 el('ms').textContent=Math.round(n*1000/35)+' ms before death';
 el('axis').innerHTML='<span></span>';
 for(let k=35;k>=1;k--)el('axis').innerHTML+='<span class="label">'+(k%5===0||k===1?k:'')+'</span>';
 for(const d of ['L','R']){
   const side=d==='L'?'left':'right',row=el(d);
   row.innerHTML='<span class="label">'+side+'</span>';
   for(let k=35;k>=1;k--){
     const x=c[d][k-1],tile=document.createElement('div');
     tile.className='cell '+kind(x)+(n===k?' focus':'');
     tile.title=k+' tics early / '+outcome(x);
     tile.textContent=x===36?'+':x===0?'·':x<0?'×':'~';
     tile.onclick=()=>jump(i,k);row.append(tile)
   }
   const x=c[d][n-1];
   el(side).textContent=outcome(x);
   el(side+'Time').textContent=x===36?'Alive through tic '+(c.death+35):'Death at tic '+(c.death+x)
 }
 const latest=c.L.findIndex((x,k)=>Math.max(x,c.R[k])===36)+1;
 el('story').textContent=({122:'Try left at 10, 9 and 8 tics early. Both 10 and 8 work. At 9 you die two tics sooner than if you had stayed still.',0:'Starting right five tics early buys you one tic. Start ten tics early and you are still alive when the replay ends.',160:'Starting right works at nine and seven tics early. At eight, both moves fail.'})[i]||'The latest successful start here is '+latest+' tics before death. Survival is only measured through tic '+(c.death+35)+'.';
}
slider.oninput=seeds.onchange=render;
el('prev').onclick=()=>jump((+seeds.value+255)%256,36-slider.value);
el('next').onclick=()=>jump((+seeds.value+1)%256,36-slider.value);
jump(122,9)
</script></body></html>"""
Path("index.html").write_text(
    page.replace("DATA_HERE", json.dumps(read(), separators=(",", ":")))
)
