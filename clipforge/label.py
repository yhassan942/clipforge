"""The labeling page: plays one moment at a time and takes one key.

It never shows the AI's score, where the moment came from, or which split it
is in, so the labels are the owner's own opinion.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .config import Config
from .db import Database
from .testset import KINDS, LABELS, save_label

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ClipForge labels</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{font-family:Segoe UI,system-ui,sans-serif;background:#14161a;color:#e6e6e6;margin:0 auto;padding:16px;max-width:900px}
video{width:100%;max-height:62vh;background:#000;border-radius:8px}
.row{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0;align-items:center} .muted{color:#9aa4b2;font-size:14px}
button{background:#2b3038;color:#e6e6e6;border:2px solid transparent;border-radius:8px;padding:10px 16px;font-size:15px;cursor:pointer}
button.good{background:#238636} button.bad{background:#8b2c2c} button[aria-pressed=true]{border-color:#f0b429}
button:focus-visible,input:focus-visible{outline:2px solid #58a6ff}
input{flex:1;min-width:200px;background:#1c1f25;color:#e6e6e6;border:1px solid #3a404a;border-radius:8px;padding:10px;font-size:15px}
#err{color:#ff7b72}</style></head><body>
<div class="row"><b id="who"></b><span class="muted" id="count"></span><span id="err" role="alert"></span></div>
<video id="v" controls autoplay></video>
<div class="row" id="kinds"></div>
<div class="row"><input id="why" maxlength="500" placeholder="Reason (optional). Press R to type, Enter to go back" aria-label="Reason"></div>
<div class="row"><button class="good" data-l="good">Good (G)</button><button class="bad" data-l="bad">Bad (B)</button>
<button data-l="skip">Skip (S)</button><button id="undo">Undo last (U)</button></div>
<p class="muted">Good = you would post this moment if it were cut well. Judge the moment, not the framing.<br>
Type first if you want one (1 to 4), then G, B or S. Left/Right: jump 5s. Space: pause. F: 1.5x speed.
Playback starts 20s before the moment; go back for more of the lead-up.</p>
<script>
const $=id=>document.getElementById(id), KINDS=__KINDS__; let cur=null, kind='', last=null, busy=false, rate=1;
KINDS.forEach((k,i)=>{const b=document.createElement('button');b.textContent=`${k} (${i+1})`;b.dataset.k=k;b.onclick=()=>pick(k);$('kinds').append(b)});
function pick(k){kind=kind===k?'':k;document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===kind))}
async function next(id){
  const d=await (await fetch('/api/label/next'+(id?'?id='+id:''))).json();
  cur=d.moment;kind='x';pick('x');$('why').value='';$('count').textContent=`${d.done} of ${d.total} labeled · ${d.good} good, ${d.bad} bad`;
  if(!cur){$('who').textContent='All done, thank you.';$('v').removeAttribute('src');$('v').load();return}
  $('who').textContent=cur.streamer;$('v').src='/label/video/'+cur.id;
  $('v').onloadedmetadata=()=>{$('v').currentTime=Math.max(0,cur.peak-20);$('v').playbackRate=rate;$('v').play().catch(()=>{})};
}
async function send(id,label){
  if(busy)return;busy=true;$('err').textContent='';
  try{const r=await fetch('/api/label/'+id,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({label,kind,reason:$('why').value})});if(!r.ok)throw new Error(r.status);
    if(label){last=id;await next()}else{last=null;await next(id)}}
  catch(e){$('err').textContent='Not saved ('+e.message+'). Try again.'}finally{busy=false}
}
const label=l=>cur&&send(cur.id,l), undo=()=>last&&send(last,null);
document.querySelectorAll('[data-l]').forEach(b=>b.onclick=()=>{label(b.dataset.l);b.blur()});$('undo').onclick=undo;
document.addEventListener('keydown',e=>{
  if(e.target===$('why')){if(e.key==='Enter'||e.key==='Escape')$('why').blur();return}
  if(e.ctrlKey||e.metaKey||e.altKey||e.repeat&&!e.key.startsWith('Arrow'))return;
  const v=$('v'),k=e.key.toLowerCase(),keys={g:()=>label('good'),b:()=>label('bad'),s:()=>label('skip'),u:undo,r:()=>$('why').focus(),
    ' ':()=>v.paused?v.play():v.pause(),arrowleft:()=>v.currentTime-=5,arrowright:()=>v.currentTime+=5,f:()=>v.playbackRate=rate=rate===1?1.5:1};
  if(KINDS[k-1])keys[k]=()=>pick(KINDS[k-1]);
  if(keys[k]){e.preventDefault();keys[k]()}
},true);
next().catch(e=>$('err').textContent='Could not load: '+e.message);
</script></body></html>"""


class LabelIn(BaseModel):
    label: str | None = None
    kind: str = ""
    reason: str = ""


def label_router(db: Database, cfg: Config) -> APIRouter:
    router = APIRouter()

    @router.get("/label", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.replace("__KINDS__", json.dumps(KINDS))

    @router.get("/api/label/next")
    def next_moment(id: int | None = None) -> dict:
        rows = db.query("SELECT id, streamer, preview_peak_s, label FROM test_moments ORDER BY show_order, id")
        todo = [r for r in rows if (r["id"] == id if id else r["label"] is None)]
        moment = {"id": todo[0]["id"], "streamer": todo[0]["streamer"], "peak": todo[0]["preview_peak_s"]} if todo else None
        labels = [r["label"] for r in rows if r["label"]]
        return {"moment": moment, "total": len(rows), "done": len(labels),
                "good": labels.count("good"), "bad": labels.count("bad")}

    @router.get("/label/video/{moment_id}")
    def video(moment_id: int) -> FileResponse:
        row = db.get("test_moments", moment_id)
        if not row or not Path(row["preview_path"]).exists():
            raise HTTPException(404)
        return FileResponse(row["preview_path"], media_type="video/mp4")

    @router.post("/api/label/{moment_id}")
    def save(moment_id: int, body: LabelIn) -> dict:
        if body.label is not None and body.label not in LABELS or body.kind and body.kind not in KINDS:
            raise HTTPException(422, "unknown label or type")
        if not db.get("test_moments", moment_id):
            raise HTTPException(404)
        save_label(db, cfg, moment_id, body.label, body.kind, body.reason)
        return {"ok": True}

    return router
