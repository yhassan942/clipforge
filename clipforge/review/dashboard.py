"""A small local web page at http://127.0.0.1:8000 showing what ClipForge is
doing: watched streams, the approval queue, posted clips and health.

It binds to 127.0.0.1 only, so nothing outside this machine can reach it. The page
is one HTML file that polls /api/status every 3 seconds; no build step.
"""
from __future__ import annotations

import shutil
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from ..config import ROOT
from ..measure import stats
from ..measure.label import label_router
from ..pipeline.taste import progress
from .discord_bot import REJECT_REASONS

if TYPE_CHECKING:
    from ..supervisor import Supervisor

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>ClipForge</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Segoe UI,system-ui,sans-serif;background:#14161a;color:#e6e6e6;margin:0;padding:20px}
h1{font-size:20px;margin:0 0 4px} h2{font-size:15px;margin:26px 0 8px;color:#9aa4b2;text-transform:uppercase;letter-spacing:.05em}
table{border-collapse:collapse;width:100%} td,th{padding:7px 10px;text-align:left;border-bottom:1px solid #262a31;font-size:14px}
th{color:#9aa4b2;font-weight:600}
.bar{height:8px;background:#262a31;border-radius:4px;width:160px;position:relative}
.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:#3fb950}
.bar b{position:absolute;top:-3px;bottom:-3px;width:2px;background:#f0b429}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}
.card{background:#1c1f25;border-radius:10px;padding:10px} .card video{width:100%;border-radius:6px;background:#000}
.card p{margin:6px 0;font-size:13px} .muted{color:#9aa4b2}
button{background:#2b3038;color:#e6e6e6;border:0;border-radius:6px;padding:6px 10px;cursor:pointer;font-size:13px;margin-right:4px}
button.ok{background:#238636} button.no{background:#8b2c2c} .flag{color:#f0b429}
</style></head><body>
<h1>ClipForge</h1><div class="muted" id="health" style="white-space:pre-line">loading…</div>
<h2>Live</h2><table><thead><tr><th>Streamer</th><th>Platform</th><th>Viewers</th><th>Hype / threshold</th><th>Chat msgs</th><th>Buffer</th><th></th></tr></thead><tbody id="live"></tbody></table>
<h2>Waiting for approval</h2><div class="cards" id="pending"></div>
<h2>Posting</h2><p id="postmode" class="muted" style="font-size:14px"></p><div id="postbtn"></div>
<table><thead><tr><th>Clip</th><th>Platform</th><th>Status</th><th></th></tr></thead><tbody id="posts"></tbody></table>
<h2>Clip quality</h2><div id="quality" class="muted">loading…</div>
<h2>What it has learned from you</h2><div id="taste" class="muted"></div>
<h2>Recent</h2><table><thead><tr><th>Clip</th><th>Streamer</th><th>Score</th><th>Status</th><th>Ready after</th><th>File</th></tr></thead><tbody id="recent"></tbody></table>
<script>
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let pendingSig='';const shown={};const REASONS=__REASONS__;
function reject(id,reason){act(`/api/clips/${id}/reject?reason=${reason}&note=${encodeURIComponent(document.getElementById('note'+id).value)}`);}
async function act(url){await fetch(url,{method:'POST'});tick();}
async function tick(){
  let d; try{d=await (await fetch('/api/status')).json();}catch(e){document.getElementById('health').textContent='ClipForge is not responding';return;}
  const h=d.health;
  document.getElementById('health').textContent=`profile ${h.profile} · queue ${h.queue} · disk ${h.free_gb} GB free · LLM today $${h.llm_cost} · ${h.paused?'PAUSED':'running'}\n${h.pipeline}`;
  document.getElementById('live').innerHTML=d.sessions.map(s=>{
    const max=Math.max(s.threshold*2,1), w=Math.min(100,s.hype/max*100), t=Math.min(100,s.threshold/max*100);
    return `<tr><td>${esc(s.streamer)}${s.discovered?' <span class="muted">(discovered)</span>':''}</td><td>${esc(s.platform)}</td><td>${s.viewers.toLocaleString()}</td>
    <td><div class="bar"><i style="width:${w}%"></i><b style="left:${t}%"></b></div> <span class="muted">${s.hype.toFixed(1)} / ${s.threshold.toFixed(1)}</span></td>
    <td>${s.chat_messages}</td><td>${s.segments} seg${s.restarts?` · ${s.restarts} restarts`:''}</td>
    <td><button onclick="act('/api/sessions/${encodeURIComponent(s.key)}/clip')">Clip now</button></td></tr>`}).join('')||'<tr><td colspan="7" class="muted">No streams being watched.</td></tr>';
  const sig=d.pending.map(c=>c.id+':'+c.start_s+':'+c.end_s+':'+c.layout).join(',');
  if(sig!==pendingSig){pendingSig=sig;
    document.getElementById('pending').innerHTML=d.pending.map(c=>`<div class="card"><video controls preload="metadata" src="/preview/${c.id}?v=${c.start_s}-${c.end_s}-${c.layout}"></video>
    <p><b>${esc(c.title)}</b></p>${c.auto?'<p class="flag">Posts by itself. Your answer still counts.</p>':''}<p class="muted">${esc(c.streamer)} · score ${Math.round(c.score)} · ${Math.round(c.end_s-c.start_s)}s · ${esc(c.layout)}</p>
    ${c.flags.length?`<p class="flag">${esc(c.flags.join(', '))}</p>`:''}
    <button class="ok" onclick="act('/api/clips/${c.id}/approve')">Approve</button><button class="no" onclick="this.nextElementSibling.hidden=false;this.hidden=true">Reject</button><div hidden><p class="muted">Why? It learns from this.</p><input id="note${c.id}" maxlength="500" placeholder="In your own words (optional), then pick one" style="width:100%;box-sizing:border-box;background:#14161a;color:#e6e6e6;border:1px solid #2b3038;border-radius:6px;padding:6px">
    ${REASONS.map(r=>`<button class="no" style="margin-top:4px" onclick="reject(${c.id},'${encodeURIComponent(r)}')">${esc(r)}</button>`).join('')}<button style="margin-top:4px" onclick="reject(${c.id},'')">no reason</button></div></div>`).join('')||'<span class="muted">Nothing waiting.</span>';}
  const P=d.posting, set=(id,html)=>{if(shown[id]!==html){shown[id]=html;document.getElementById(id).innerHTML=html;}};    // only when changed: a rebuilt button loses the click
  document.getElementById('postmode').textContent=P.summary;
  set('postbtn',`<button class="${P.auto?'':'ok'}" onclick="act('/api/posting/auto?on=false')">Ask me</button><button class="${P.auto?'ok':''}" onclick="act('/api/posting/auto?on=true')">Auto-post</button><button class="${P.paused?'ok':'no'}" onclick="act('/api/posting/pause?on=${!P.paused}')">${P.paused?'Resume posting':'Pause all posting'}</button>`);
  set('posts',P.rows.map(r=>`<tr><td>${esc(r.title)}</td><td>${esc(r.platform)}${r.auto?' <span class="muted">(auto)</span>':''}</td><td>${esc(r.note)}</td><td>${r.url?`<a style="color:#58a6ff" href="${esc(r.url)}" target="_blank" rel="noopener">open</a>`:''}${r.status==='failed'?`<button onclick="act('/api/posts/${r.id}/retry')">Try again</button>`:''}${r.status==='unconfirmed'?`<button class="ok" onclick="act('/api/posts/${r.id}/settle?online=true')">It is up</button><button onclick="if(confirm('Did you look? If it is online, this posts it twice.'))act('/api/posts/${r.id}/settle?online=false')">Not there, post again</button>`:''}</td></tr>`).join('')||'<tr><td colspan="4" class="muted">No posts yet.</td></tr>');
  const L=d.learning, rules=(k,w)=>(L.rules[k]||[]).map(r=>`<p><b>${w}</b> ${esc(r.rule)} <span class="muted">(${r.support} clips for, ${r.against} against)</span></p>`).join('');
  document.getElementById('taste').innerHTML=`<p>You approved ${L.recent.approved} of the last ${L.recent.of} clips${L.before.of?`, and ${L.before.approved} of the ${L.before.of} before that`:''}.</p>`
    +(rules('wants','You like:')+rules('avoids','You reject:')||'<p>It needs at least 2 approved and 2 rejected clips to start.</p>');
  document.getElementById('recent').innerHTML=d.recent.map(c=>`<tr><td>${esc(c.title)}</td><td>${esc(c.streamer)}</td><td>${Math.round(c.score)}</td><td>${esc(c.status)}</td><td>${c.ready_s??'-'}s</td><td class="muted">${esc(c.file)}</td></tr>`).join('');
}
const pct=x=>Math.round(x*100)+'%';
async function quality(){
  let q; try{q=await (await fetch('/api/quality')).json();}catch(e){return;}
  const group=(name,rows)=>rows.length?`<h3 style="font-size:14px;margin:14px 0 4px">${name}</h3><table><tbody>`+rows.map(g=>`<tr><td style="width:220px">${esc(g.name)}</td><td style="width:90px">${g.approved} of ${g.of}</td>
    <td style="width:170px"><div class="bar" title="really between ${pct(g.low)} and ${pct(g.high)}"><i style="left:${g.low*100}%;width:${(g.high-g.low)*100}%;opacity:.35"></i><b style="left:${g.approved/g.of*100}%"></b></div></td>
    <td class="muted">really between ${pct(g.low)} and ${pct(g.high)}${g.of<q.enough?', too few to compare':''}</td></tr>`).join('')+'</tbody></table>':'';
  const total=q.steps.reduce((n,s)=>n+s.n,0);
  document.getElementById('quality').innerHTML=`<p>You approved ${q.approved} of ${q.of} clips you judged.${q.ranking===null?'':` An approved clip scored above a rejected one ${pct(q.ranking)} of the time (50% is a coin flip).`}</p>`
    +`<p>${q.auto.score===null?'Auto-post: no score can be recommended yet, there are too few decisions.':`Auto-post: a score of ${q.auto.score} looks safe (${q.auto.approved} of ${q.auto.of} approved).`}</p>`
    +group('By score',q.by_score)+group('By kind',q.by_kind)+group('By signals',q.by_signals)+group('By streamer',q.by_streamer)
    +(q.reasons.length?`<p>Why you rejected: ${q.reasons.map(r=>`${esc(r[0])} ${r[1]}`).join(', ')}</p>`:'')
    +(total?`<h3 style="font-size:14px;margin:14px 0 4px">What happened to ${total} moments in the last ${q.days} days</h3><table><tbody>`+q.steps.map(s=>`<tr><td style="width:220px">${esc(s.name)}</td><td style="width:90px">${s.n}</td><td><div class="bar"><i style="width:${s.n/total*100}%"></i></div></td></tr>`).join('')+'</tbody></table>':'');
}
tick();setInterval(tick,3000);quality();setInterval(quality,60000);
</script></body></html>"""


def create_app(sup: "Supervisor") -> FastAPI:
    """The page and every address it calls. Most of them only pass the click on to the supervisor."""
    app = FastAPI(title="ClipForge", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def only_this_page(request: Request, call_next):
        """Refuse clicks that come from another website."""
        # Any website open in the browser can send a POST to this address, and a
        # POST here can publish a clip. Browsers always name the sending site.
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and urlparse(origin).netloc != request.headers.get("host"):
            return PlainTextResponse("only the dashboard itself may do that", 403)
        return await call_next(request)

    app.include_router(label_router(sup.db, sup.cfg))

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        """The page itself."""
        return PAGE.replace("__REASONS__", json.dumps(REJECT_REASONS))

    @app.get("/api/status")
    def status() -> dict:
        """Everything the page shows, asked again every few seconds."""
        sessions = [{
            "key": s.status.key, "streamer": s.status.streamer, "platform": s.status.platform,
            "viewers": s.status.viewers, "discovered": s.status.discovered, "hype": round(s.last_hype, 2),
            "threshold": round(s.detector.threshold, 2), "chat_messages": s.chat_messages,
            "segments": len(s.recorder.ring.segments), "restarts": s.recorder.restarts,
            "minutes": round((time.time() - s.started) / 60),
        } for s in sup.sessions.values()]
        pending = sup.db.query("SELECT * FROM clips WHERE approval_status = 'pending' ORDER BY id DESC LIMIT 30")
        recent = sup.db.query("SELECT * FROM clips WHERE approval_status != 'pending' ORDER BY id DESC LIMIT 40")
        return {
            "sessions": sessions,
            "pending": [{"id": c["id"], "title": c["title"], "streamer": c["streamer"], "score": c["score"],
                         "start_s": c["start_s"], "end_s": c["end_s"], "layout": c["layout"],
                         "auto": bool(c.get("auto_post")),
                         "flags": c.get("quality_flags") or []} for c in pending],
            "recent": [{"id": c["id"], "title": c["title"], "streamer": c["streamer"], "score": c["score"],
                        "status": c["approval_status"], "file": c["file_path"],
                        "ready_s": (c.get("timings") or {}).get("total_since_moment")} for c in recent],
            "posting": {"auto": sup.posting.auto, "paused": sup.posting.paused, "summary": sup.posting.summary(),
                        "rows": sup.posting.rows()},
            "learning": progress(sup.cfg, sup.db),
            "health": {"profile": sup.cfg.settings.hardware_profile, "queue": sup.queue.qsize(),
                       "pipeline": sup.pipeline_summary(),
                       "free_gb": round(shutil.disk_usage(ROOT).free / 1e9),
                       "llm_cost": f"{sup.db.llm_cost_today():.3f}",
                       "paused": bool(sup.sessions) and all(s.detector.paused for s in sup.sessions.values())},
        }

    @app.get("/api/quality")
    def quality_numbers() -> dict:
        """The numbers of the clip quality section."""
        q = stats.quality(sup.db)
        steps = [{"name": stats.STEPS.get(s, s), "n": n} for s, n in sorted(q["steps"].items(), key=lambda i: -i[1])]
        return {**q, "steps": steps, "enough": stats.ENOUGH}

    @app.get("/preview/{clip_id}")
    def preview(clip_id: int) -> FileResponse:
        """The preview video of one clip."""
        clip = sup.db.get("clips", clip_id)
        if not clip or not Path(clip["preview_path"]).exists():
            raise HTTPException(404)
        return FileResponse(clip["preview_path"], media_type="video/mp4")

    @app.post("/api/clips/{clip_id}/approve")
    async def approve(clip_id: int) -> dict:
        """The Approve button."""
        if not await sup.approve_clip(clip_id, "dashboard"):
            raise HTTPException(409, "clip is not pending")
        return {"ok": True}

    @app.post("/api/clips/{clip_id}/reject")
    async def reject(clip_id: int, reason: str = "", note: str = "") -> dict:
        """The Reject button."""
        if reason and reason not in REJECT_REASONS:
            raise HTTPException(422, "unknown reason")
        if not await sup.reject_clip(clip_id, reason, note):
            raise HTTPException(409, "clip is not pending")
        return {"ok": True}

    @app.post("/api/posting/auto")
    async def auto_post(on: bool) -> dict:
        """The auto-post switch."""
        sup.posting.set_auto(on)
        return {"ok": True}

    @app.post("/api/posting/pause")
    async def pause_posting(on: bool) -> dict:
        """The pause switch."""
        sup.posting.pause(on)
        return {"ok": True}

    @app.post("/api/posts/{post_id}/retry")
    async def retry_post(post_id: int) -> dict:
        """"Try again" on a failed post."""
        if not sup.posting.retry(post_id):
            raise HTTPException(409, "only a failed post can be tried again")
        return {"ok": True}

    @app.post("/api/posts/{post_id}/settle")
    async def settle_post(post_id: int, online: bool) -> dict:
        """"It is up" and "Not there, post again" on a post that may be online."""
        if not sup.posting.settle(post_id, online):
            raise HTTPException(409, "that post is not waiting for an answer")
        return {"ok": True}

    @app.post("/api/sessions/{key}/clip")
    async def clip_now(key: str) -> dict:
        """"Clip now" on a live stream."""
        session = sup.sessions.get(key)
        if not session:
            raise HTTPException(404)
        sup.spawn(session.manual_clip())
        return {"ok": True}

    return app


async def serve(sup: "Supervisor", port: int) -> None:
    """Run the dashboard, reachable from this computer only."""
    import uvicorn

    config = uvicorn.Config(create_app(sup), host="127.0.0.1", port=port, log_level="warning")
    await uvicorn.Server(config).serve()
