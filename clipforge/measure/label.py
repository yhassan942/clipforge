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

from ..config import Config
from ..db import Database
from .testset import KINDS, LABELS, home, save_label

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


WHY_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Why is it good?</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{font-family:Segoe UI,system-ui,sans-serif;background:#14161a;color:#e6e6e6;margin:0 auto;padding:16px;max-width:900px}
video{width:100%;max-height:58vh;background:#000;border-radius:8px}
.row{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0;align-items:center} .muted{color:#9aa4b2;font-size:14px}
button{background:#2b3038;color:#e6e6e6;border:2px solid transparent;border-radius:8px;padding:10px 16px;font-size:15px;cursor:pointer}
button.go{background:#238636} button[aria-pressed=true]{border-color:#f0b429}
button:focus-visible,textarea:focus-visible{outline:2px solid #58a6ff}
textarea{width:100%;box-sizing:border-box;min-height:70px;background:#1c1f25;color:#e6e6e6;border:1px solid #3a404a;border-radius:8px;padding:10px;font:inherit}
#err{color:#ff7b72}</style></head><body>
<div class="row"><b id="who"></b><span class="muted" id="count"></span><span id="err" role="alert"></span></div>
<video id="v" controls autoplay></video>
<div class="row" id="kinds"></div>
<label for="why">You marked this one good. What makes it worth posting?</label>
<textarea id="why" maxlength="500" placeholder="A few words is enough: what happens, and why you would post it"></textarea>
<div class="row"><button id="back">Back</button><button class="go" id="save">Save and next (Ctrl+Enter)</button><button id="skip">Skip</button></div>
<p class="muted">This cannot change your labels. The type is optional. Playback starts 20s before the moment.</p>
<script>
const $=id=>document.getElementById(id), KINDS=__KINDS__; let all=[], i=0, kind='';
KINDS.forEach(k=>{const b=document.createElement('button');b.textContent=k;b.dataset.k=k;b.onclick=()=>pick(kind===k?'':k);$('kinds').append(b)});
function pick(k){kind=k;document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===k))}
function show(){
  $('err').textContent='';const m=all[i], n=all.filter(x=>x.reason).length;$('count').textContent=`${Math.min(i+1,all.length)} of ${all.length} · ${n} answered`;
  if(!m){$('who').textContent=n===all.length?'All done, thank you.':'That was the last one. Use Back for any you skipped.';$('v').removeAttribute('src');$('v').load();$('why').value='';return}
  $('who').textContent=m.streamer;$('why').value=m.reason;pick(m.kind);$('v').src='/label/video/'+m.id;
  $('v').onloadedmetadata=()=>{$('v').currentTime=Math.max(0,m.peak-20);$('v').play().catch(()=>{})};
}
async function save(){
  const m=all[i], reason=$('why').value.trim();if(!m)return;
  if(!reason){$('err').textContent='Write a few words, or press Skip.';return}
  try{const r=await fetch('/api/why/'+m.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind,reason})});
    if(!r.ok)throw new Error(r.status);m.reason=reason;m.kind=kind;i++;show()}
  catch(e){$('err').textContent='Not saved ('+e.message+'). Try again.'}
}
$('save').onclick=save;$('skip').onclick=()=>{if(i>=all.length)return;if($('why').value.trim()!==all[i].reason)return save();i++;show()};$('back').onclick=()=>{if(i>0){i--;show()}};
document.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter'){e.preventDefault();save()}});
fetch('/api/why').then(r=>r.json()).then(d=>{all=d;i=Math.max(0,all.findIndex(m=>!m.reason));if(all.every(m=>m.reason))i=all.length;show()})
  .catch(e=>$('err').textContent='Could not load: '+e.message);
</script></body></html>"""


class WhyIn(BaseModel):
    """What the page sends when you explain a good moment."""

    kind: str = ""
    reason: str


class LabelIn(BaseModel):
    """What the page sends when you label a moment."""

    label: str | None = None
    kind: str = ""
    reason: str = ""


def label_router(db: Database, cfg: Config) -> APIRouter:
    """The labeling page and the addresses it calls."""
    router = APIRouter()

    @router.get("/label", response_class=HTMLResponse)
    def page() -> str:
        """The page itself."""
        return PAGE.replace("__KINDS__", json.dumps(KINDS))

    @router.get("/api/label/next")
    def next_moment(id: int | None = None) -> dict:
        """The next moment without a label, or the one asked for, with the progress so far."""
        rows = db.query("SELECT id, streamer, preview_peak_s, label FROM test_moments ORDER BY show_order, id")
        todo = [r for r in rows if (r["id"] == id if id else r["label"] is None)]
        moment = {"id": todo[0]["id"], "streamer": todo[0]["streamer"], "peak": todo[0]["preview_peak_s"]} if todo else None
        labels = [r["label"] for r in rows if r["label"]]
        return {"moment": moment, "total": len(rows), "done": len(labels),
                "good": labels.count("good"), "bad": labels.count("bad")}

    def missed_good() -> list[dict]:
        """Good tuning moments the AI turned down when Stage 3 began."""
        path = home(cfg) / "why.json"
        ids = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        rows = [db.get("test_moments", i) for i in ids]
        return [r for r in rows if r and r["label"] == "good" and r["split"] == "tune"]

    @router.get("/why", response_class=HTMLResponse)
    def why_page() -> str:
        """A second page, which asks why the moments from `missed_good` are good."""
        return WHY_PAGE.replace("__KINDS__", json.dumps(KINDS))

    @router.get("/api/why")
    def why_list() -> list[dict]:
        """The moments from `missed_good`, as the page wants them."""
        return [{"id": r["id"], "streamer": r["streamer"], "peak": r["preview_peak_s"], "kind": r["kind"] or "",
                 "reason": r["reason"] or ""} for r in missed_good()]

    @router.post("/api/why/{moment_id}")
    def save_why(moment_id: int, body: WhyIn) -> dict:
        """Save your reason."""
        if body.kind and body.kind not in KINDS:
            raise HTTPException(422, "unknown type")
        if moment_id not in [r["id"] for r in missed_good()]:
            raise HTTPException(404)
        save_label(db, cfg, moment_id, "good", body.kind, body.reason)
        return {"ok": True}

    @router.get("/label/video/{moment_id}")
    def video(moment_id: int) -> FileResponse:
        """The preview of one moment."""
        row = db.get("test_moments", moment_id)
        if not row or not Path(row["preview_path"]).exists():
            raise HTTPException(404)
        return FileResponse(row["preview_path"], media_type="video/mp4")

    @router.post("/api/label/{moment_id}")
    def save(moment_id: int, body: LabelIn) -> dict:
        """Save a label."""
        if body.label is not None and body.label not in LABELS or body.kind and body.kind not in KINDS:
            raise HTTPException(422, "unknown label or type")
        if not db.get("test_moments", moment_id):
            raise HTTPException(404)
        save_label(db, cfg, moment_id, body.label, body.kind, body.reason)
        return {"ok": True}

    return router
