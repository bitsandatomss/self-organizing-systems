"""Offline forecast explorer. Aggregate by gate to keep reports compact."""

import json
from dataclasses import asdict

import numpy as np


def write_report(path, c, rows, curves):
    data = {}
    for (domain, rule), part in rows.groupby(["domain", "rule"]):
        line = curves[(curves.domain == domain) & (curves.rule == rule)]
        data.setdefault(domain, {})[int(rule)] = dict(
            model=part.model.iloc[0],
            coverage=part.covered.mean(),
            damage=part.damage.mean(),
            lines={k: line[k].tolist() for k in ("persist", "cycle2", "climate", "gru", "raw_mae")},
            gates=[
                dict(q=q, n=len(g), loss=g.raw_mae.sum(), peak=np.sort(g.peak).tolist())
                for q, g in part.groupby("radius")
            ],
        )
    payload = json.dumps([asdict(c), data], allow_nan=False)
    (path / "report.html").write_text(HTML.replace("__DATA__", payload), encoding="utf8")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Density forecasts · PAS</title>
<style>
*{box-sizing:border-box}body{background:#f5f5ef;color:#192e32;font:16px/1.5 system-ui;margin:0}
main{max-width:1100px;margin:auto;padding:4vw 3vw}h1{font-size:clamp(32px,5vw,55px);letter-spacing:-.05em;line-height:1.1;margin:18px 0}
small,b,label{font-weight:650}small{letter-spacing:.13em;color:#09675d}
section{background:white;border:1px solid #d9dfd9;border-radius:14px;margin:18px 0;padding:22px;overflow:auto}
.flex{display:flex;gap:20px;flex-wrap:wrap;align-items:center}article{flex:1;min-width:135px}
strong{display:block;font-size:30px;letter-spacing:-.04em}select,input,button{font:inherit;accent-color:#08796c;vertical-align:middle}
select,button{background:white;border:1px solid #b9cbc7;border-radius:6px;padding:5px 12px;cursor:pointer;color:#175951}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #eee;padding:8px;font-variant-numeric:tabular-nums}
th{font-size:14px}tr.active{background:#e2f6ef}p{max-width:83ch;color:#456064}h2{margin:0;font-size:21px}
svg{width:100%;min-width:580px}#notice{color:#a23d21}#legend span{margin-right:16px;display:inline-block;font-weight:600}
</style><main><small>PAS &nbsp; / &nbsp; FORECAST LAB</small>
<h1>When can we skip simulation?</h1>
<p id="setup"></p>
<div class="flex"><label>Test set <select id="domain"><option value="matched">Matched</option><option value="shifted">Density shift</option></select></label>
<label>Density tolerance <input type="range" min="0" max="1" step="any" id="tol"> <output id="value"></output></label>
<button id="reset">Reset</button></div><p id="notice"></p>
<section class="flex" id="metrics"></section>
<section><h2>Decisions by rule</h2><p>Select a rule to compare its forecasts below. Coverage counts paths inside the calibrated band before fallback. Misses count all paths exceeding tolerance after fallback.</p>
<table><thead><tr><th>Rule</th><th>Selected</th><th>Coverage</th><th>Exact</th><th>Misses</th><th>Served MAE</th><th>Final damage</th></tr></thead><tbody id="body"></tbody></table></section>
<section><h2 id="title"></h2><p>Mean absolute density error by forecast step, before fallback. The selected method minimizes average worst-step error on tuning paths.</p>
<div id="legend"></div><svg viewBox="0 0 920 260" id="chart" role="img" aria-label="Error curves by forecast step"></svg></section>
<p>Persistence repeats the last density. Cycle 2 repeats the last pair. Climate uses training means by rule and step. GRU uses the prefix and rule bits. Final damage measures the fraction of differing cells after flipping one central bit and evolving both states exactly.</p>
<p>Exact fallback starts from the last observed grid. Cost counts future exact steps only, excluding prefix, training, calibration and evaluation. Adjusting tolerance replays decisions on this test set. Use fresh data to validate any chosen setting.</p></main>
<script>
const [c,data]=__DATA__, el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(1)+'%',fmt=x=>x.toFixed(4);
let rule=c.rules[0];
el('setup').textContent=c.rules.length+' rules · '+c.width+' cells · '+c.window+' observed frames · '+c.horizon+' future steps · '+c.test+' test paths per rule · seed '+c.seed+'. Target whole-path coverage '+pct(1-c.alpha)+'.';
function render(){
const t=+el('tol').value,d=el('domain').value,a=data[d];el('value').textContent=pct(t);
el('notice').textContent=d==='matched'?'':'Initial density changed from 50% to '+pct(c.shift)+'. The original coverage target may fail.';
let total=0,exact=0,loss=0,miss=0,cov=0;
el('body').innerHTML=c.rules.map(r=>{
const v=a[r];let n=0,e=0,l=0,m=0;
for(const g of v.gates){n+=g.n;if(g.q>t)e+=g.n;else{l+=g.loss;m+=g.peak.filter(x=>x>t).length}}
total+=n;exact+=e;loss+=l;miss+=m;cov+=n*v.coverage;
return '<tr class="'+(r===rule?'active':'')+'"><td><button data-rule="'+r+'">'+r+'</button></td>'+[v.model,pct(v.coverage),pct(e/n),pct(m/n),fmt(l/n),pct(v.damage)].map(x=>'<td>'+x+'</td>').join('')+'</tr>'
}).join('');
el('metrics').innerHTML=[['Steps skipped',pct(1-exact/total)],['Band coverage',pct(cov/total)],['Served MAE',fmt(loss/total)],['All paths missed',pct(miss/total)],['Accepted misses',total===exact?'—':pct(miss/(total-exact))]].map(([k,v])=>'<article>'+k+'<strong>'+v+'</strong></article>').join('');
const v=a[rule],colors={persist:'#a24a21',cycle2:'#7051ad',climate:'#046bad',gru:'#00765a'};
el('title').textContent='Rule '+rule+'  /  '+v.model+' selected';
const keys=Object.keys(colors),max=Math.max(.01,...keys.map(k=>Math.max(...v.lines[k])));
el('legend').innerHTML=keys.map(k=>'<span style="color:'+colors[k]+'">'+k+'  '+fmt(v.lines[k].reduce((a,b)=>a+b,0)/c.horizon)+'</span>').join('');
const X=i=>65+830*i/Math.max(1,c.horizon-1),Y=y=>224-200*y/max;
let s='';
for(let i=0;i<=4;i++){let y=max*i/4;s+='<path stroke="#dedede" d="M65 '+Y(y)+'h830"/><text y="'+(Y(y)+5)+'">'+y.toFixed(3)+'</text>'}
for(let i=0;i<c.horizon;i+=Math.ceil(c.horizon/12))s+='<text x="'+X(i)+'" y="250">'+(i+1)+'</text>';
for(const k of keys)s+='<polyline stroke="'+colors[k]+'" fill="none" stroke-width="3" stroke-linecap="round" points="'+v.lines[k].map((y,i)=>X(i)+','+Y(y)).join(' ')+' '+(X(c.horizon-1)+.1)+','+Y(v.lines[k].at(-1))+'"/>';
el('chart').innerHTML=s;
}
el('body').onclick=e=>{if(e.target.dataset.rule){rule=+e.target.dataset.rule;render()}};
el('domain').onchange=el('tol').oninput=render;
el('reset').onclick=()=>{el('tol').value=c.tolerance;el('domain').value='matched';rule=c.rules[0];render()};
el('reset').click();
</script></html>"""
