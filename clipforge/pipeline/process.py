"""Takes one detected moment from a raw snapshot to a finished clip.

Order: transcribe -> pick the window -> quality check -> rank with the LLM ->
choose layout -> render. Each stage's time is recorded so slow stages show up.
The same function serves live streams and VOD replays.
"""
from __future__ import annotations

import asyncio
import re
import shutil
import time
from dataclasses import dataclass, field, fields as fields_of
from pathlib import Path

from ..config import Config
from ..db import Database
from ..render.compose import compose
from ..render.edit import pieces_from_json, plan_edit, wasted_words
from ..util import ffmpeg as ff
from ..util.log import get_logger
from . import look, package
from .names import fix_names, known_names
from .quality import FLAG_PENALTY, check_quality
from .rank import Example, NotJudged, RankContext, RankResult, example_lines, rank
from .taste import EXPLORE, about_taste, why_rejected, adjustment as taste_points, load as load_taste, notes as taste_notes, tag as tag_clip
from .transcribe import Transcript, Word, transcribe
from .window import full_thought, refine_window

log = get_logger("pipeline.process")


@dataclass
class MomentJob:
    """Everything known about one moment before the AI sees it. Saved to the database while it waits."""

    streamer: str
    platform: str
    handle: str
    snapshot_path: Path
    peak_offset_s: float
    tier: int = 2
    category: str = ""
    stream_title: str = ""
    hype_peak: float = 0.0
    chat_z: float = 0.0
    audio_z: float = 0.0
    motion_z: float = 0.0
    chat_sample: list[str] = field(default_factory=list)
    moment_ts: float = field(default_factory=time.time)
    footage_ts: float | None = None    # where the peak is in a replayed recording; live it is moment_ts
    run: str = ""                      # one replay's clips are only compared with each other
    moment_id: int | None = None
    reason: str = "auto"
    force: bool = False          # manual clips skip the minimum-score gate
    signals: list[str] = field(default_factory=list)        # evidence lines, for the editor and Discord
    signal_kinds: list[str] = field(default_factory=list)
    strong: bool = False                                    # viewer consensus or "clip that"
    viewer_titles: list[str] = field(default_factory=list)
    context_lines: list[str] = field(default_factory=list)  # speech in the 2 minutes before the footage
    sound: str = ""                                         # the loudness around the peak, in words
    transcript: Transcript | None = None                    # kept while held, so a retry skips Whisper
    candidate_id: int | None = None                         # row in the candidates table
    max_age_minutes: float | None = None                    # set after a restart: how old it may be, instead of the usual limit

    def to_json(self) -> dict:
        """Everything but the transcript, so the job can be done again after a restart or in a test."""
        out = {f.name: getattr(self, f.name) for f in fields_of(self) if f.name != "transcript"}
        return {**out, "snapshot_path": str(self.snapshot_path)}

    @classmethod
    def from_json(cls, data: dict) -> "MomentJob":
        """Read a saved job. Fields from an older version are ignored."""
        known = {f.name for f in fields_of(cls)}
        return cls(**{**{k: v for k, v in data.items() if k in known}, "snapshot_path": Path(data["snapshot_path"])})


def snap_to_words(start: float | None, end: float | None, words: list[Word], snapshot_dur: float,
                  min_len: float, max_len: float) -> tuple[float, float] | None:
    """Turn the editor's start and end into a clean cut, or None if unusable.

    The start moves to the beginning of the nearest word (so no word is
    clipped) and the end to just after the word being spoken there.
    """
    if start is None or end is None:
        return None
    start, end = max(0.0, float(start)), min(snapshot_dur, float(end))
    if end - start < 4:
        return None
    for word in words:
        if word.start - 0.6 <= start <= word.end:
            start = max(0.0, word.start - 0.12)
            break
    for word in reversed(words):
        if word.start <= end <= word.end + 0.6:
            end = min(snapshot_dur, word.end + 0.35)
            break
    if end - start < min_len:
        # Too short to post: give the payoff room to breathe, then add setup.
        end = min(snapshot_dur, end + min(1.5, min_len - (end - start)))
        start = max(0.0, end - min_len)
    if end - start > max_len:
        start = end - max_len
    return round(start, 2), round(end, 2)


def owner_examples(db: Database, before: int | None = None) -> list[Example]:
    """Every clip the owner approved or rejected, newest first. This is how the
    editor learns the house taste: each tap becomes an example. `before` leaves out
    that clip and later ones, so a test sees only what was known at the time."""
    rows = db.query("SELECT approval_status, what_happens, reject_reason, reject_note, clip_type FROM clips WHERE kind = 'short' "
                    "AND approval_status IN ('approved', 'rejected') AND what_happens != '' AND id < ? "
                    "ORDER BY COALESCE(approved_at, 0) DESC, id DESC", (before if before is not None else 1 << 60,))
    return [Example(r["approval_status"] == "approved", r["clip_type"] or "other", r["what_happens"],
                    "" if r["approval_status"] == "approved" else why_rejected(r) or "not good enough")
            for r in about_taste(rows)]


def labeled_examples(db: Database, skip_channel: str = "") -> list[Example]:
    """The owner's good and bad labels on the tuning channels. `eval` leaves out
    the channel it is scoring; held-back labels are never used at all."""
    rows = db.query("SELECT * FROM test_moments WHERE split = 'tune' AND label IN ('good', 'bad') "
                    "AND COALESCE(what_happens, '') != '' AND channel != ? ORDER BY show_order, id", (skip_channel,))
    return [Example(r["label"] == "good", r["kind"] or "other", r["what_happens"], r["reason"] or "") for r in rows]


def taste_examples(db: Database, each: int = 6, kind: str = "") -> list[str]:
    """Those choices as prompt lines, the same kind of moment first."""
    return example_lines(owner_examples(db), kind, each)


def _slug(text: str) -> str:
    """A name that is safe as a folder name."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "clip"


def frame_times(duration: float, peak: float) -> list[float]:
    """Where to grab stills for the editor: 5 spread over the footage and 3
    around the peak, skipping any within a second of another."""
    wanted = [duration * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)] + [peak - 2, peak, peak + 2]
    out: list[float] = []
    for t in sorted(min(max(0.2, t), max(0.2, duration - 0.3)) for t in wanted):
        if all(abs(t - o) >= 1.0 for o in out):
            out.append(round(t, 1))
    return out


def payoff_times(duration: float, payoff: float) -> list[float]:
    """Nine frames for the judge: three for the setup and the end, six around the payoff."""
    wanted = [payoff - 12, payoff - 7, payoff - 3, payoff - 1.5, payoff - 0.5, payoff + 0.5, payoff + 1.5, payoff + 3, payoff + 6]
    return sorted({round(min(max(0.2, t), max(0.2, duration - 0.3)), 1) for t in wanted})


async def build_edit(snapshot: Path, start: float, end: float, words: list[Word], payoff: float | None,
                     cfg: Config, note: dict | None = None) -> list:
    """Plan jump cuts, cold open and zoom for [start, end]. The payoff is shown
    first only when it is something to see and does not spoil the clip."""
    e = cfg.settings.edit
    quiet: list[tuple[float, float]] = []
    if e.jump_cuts:
        rel = await asyncio.to_thread(ff.quiet_intervals, snapshot, start=start, duration=end - start)
        quiet = [(start + a, start + b) for a, b in rel]
    dips: list[tuple[float, float]] = []
    if e.cut_fillers and wasted_words([w for w in words if start < w.end and w.start < end]):
        rel = await asyncio.to_thread(ff.sound_dips, snapshot, start=start, duration=end - start, below_db=e.dip_db)
        dips = [(start + a, start + b) for a, b in rel]
    return plan_edit(start, end, words, quiet, payoff, dips=dips, jump_cuts=e.jump_cuts, cold_open=e.cold_open and good_cold_open(note),
                     zoom=e.zoom_on_payoff, min_pause=e.min_pause_s, max_removed_share=e.max_removed_share,
                     min_len=cfg.settings.clip.min_len_s)


def good_cold_open(note: dict | None) -> bool:
    """May the payoff be shown first? Only when it can be seen and does not give the clip away."""
    return bool(note and note.get("visual") and not note.get("spoils"))


def pick_payoff(result_payoff: float | None, peak: float, start: float, end: float) -> float | None:
    """The editor's payoff when it falls inside the cut, else the detector peak."""
    for t in (result_payoff, peak):
        if t is not None and start + 0.5 < float(t) < end - 0.3:
            return round(float(t), 2)
    return None


@dataclass
class Judgment:
    """What the AI editor decided, and what it was looking at."""
    result: RankResult
    score: float
    rejected: bool
    start: float
    end: float
    window_reason: str
    flags: list[str]
    transcript: Transcript
    info: dict
    timings: dict[str, float]
    usage: dict
    testing: bool = False           # judged without the learned taste


def _record_judgment(db: Database, job: MomentJob, usage: dict, j: Judgment | None) -> None:
    """Store tokens, and the verdict when there is one, on the candidate's row.
    A held moment is judged more than once, so tokens add up."""
    if not job.candidate_id:
        return
    row = db.get("candidates", job.candidate_id) or {}
    fields = dict(input_tokens=(row.get("input_tokens") or 0) + usage["input"],
                  output_tokens=(row.get("output_tokens") or 0) + usage["output"],
                  cost_usd=(row.get("cost_usd") or 0) + usage["cost"])
    if j:
        r = j.result
        fields.update(verdict=r.verdict, score=j.score, reason=r.reason, step="editor" if j.rejected else "judged",
                      ratings_json={"hook": r.hook, "payoff": r.payoff, "standalone": r.standalone,
                                    "raw_score": r.score, "category": r.category, "flags": j.flags,
                                    "what_happens": r.what_happens, "source": r.source, "quote": r.quote,
                                    "quote_s": r.quote_s, "frame_s": r.frame_s, "frame_shows": r.frame_shows,
                                    "test": r.test_note, "checks": r.checks})
    db.update("candidates", job.candidate_id, **fields)


async def judge_moment(job: MomentJob, cfg: Config, db: Database, *, taste: list[Example] | None = None,
                       learned: dict | None = None,
                       cache_dir: Path | None = None) -> Judgment:
    """Transcribe, grab frames and ask the AI editor. Renders nothing.
    `eval` calls this directly, so it measures the same judgment live uses."""
    s = cfg.settings
    if learned is None:         # `eval` passes its own examples and must not use live choices
        learned = load_taste(cfg) if taste is None else {}
    # Always hiding what the owner used to dislike would leave nothing new to learn from.
    testing = bool(learned.get("counts")) and not job.force and int(job.moment_ts) % EXPLORE == 0
    if testing:
        learned = {}
    timings: dict[str, float] = {}
    info = await asyncio.to_thread(ff.probe, job.snapshot_path)
    snapshot_dur = info["duration"]

    t = time.time()
    if job.transcript is None:
        job.transcript = await asyncio.to_thread(transcribe, job.snapshot_path)
    transcript = job.transcript
    timings["transcribe"] = round(time.time() - t, 2)

    t = time.time()
    # A first guess at the cut from pauses and sentence starts. The AI editor
    # below usually replaces it; this is the fallback and the quality sample.
    start, end, window_reason = refine_window(
        job.peak_offset_s, snapshot_dur, transcript.words,
        min_len=s.clip.min_len_s, max_len=s.clip.max_len_s, target_len=s.clip.target_len_s)
    frames = await asyncio.to_thread(ff.gray_frames, job.snapshot_path, start=start, duration=end - start)
    flags = check_quality(frames, transcript.words, start, end)
    stills: list = []
    stills_dir = job.snapshot_path.with_name(job.snapshot_path.stem + "_frames")
    if s.rank.send_frames and cfg.env.get("DEEPSEEK_API_KEY"):
        stills = await asyncio.to_thread(ff.grab_frames, job.snapshot_path,
                                         frame_times(snapshot_dur, job.peak_offset_s), stills_dir)
    timings["window_quality"] = round(time.time() - t, 2)

    t = time.time()
    ctx = RankContext(
        streamer=job.streamer, platform=job.platform, tier=job.tier, category=job.category,
        stream_title=job.stream_title, peak_offset_s=job.peak_offset_s, hype_peak=job.hype_peak,
        chat_z=job.chat_z, audio_z=job.audio_z, motion_z=job.motion_z, start_s=start, end_s=end,
        quality_flags=flags, words=transcript.words, chat_sample=job.chat_sample,
        snapshot_dur=snapshot_dur, taste=owner_examples(db) + labeled_examples(db) if taste is None else taste, frames=stills,
        notes=taste_notes(learned.get("rules") or {}),
        context_lines=job.context_lines, viewer_titles=job.viewer_titles, signals=job.signals,
        strong=job.strong, cache_dir=cache_dir, sound=job.sound, force=job.force,
        more_frames=lambda t: ff.grab_frames(job.snapshot_path, payoff_times(snapshot_dur, t), stills_dir / "payoff"))
    try:
        result = await rank(ctx, cfg, db)
    except NotJudged:
        _record_judgment(db, job, ctx.usage, None)
        raise
    finally:
        shutil.rmtree(stills_dir, ignore_errors=True)
    timings["rank"] = round(time.time() - t, 2)

    if result.verdict.lower() != "skip" or job.force:
        # The editor's cut when it is sane, then moved to where nobody is mid-sentence.
        edited = snap_to_words(result.start_s, result.end_s, transcript.words, snapshot_dur,
                               s.clip.min_len_s, s.clip.max_len_s)
        if edited:
            (start, end), window_reason = edited, "editor's cut"
        clean = full_thought(start, end, transcript.words, snapshot_dur, payoff=result.payoff_s,
                             min_len=s.clip.min_len_s, max_len=s.clip.max_len_s)
        if clean:
            start, end = clean
        elif not job.force:
            result.verdict, result.reason = "skip", f"no clean cut: it starts or ends mid-sentence. {result.reason}"
    score = max(0.0, result.score - FLAG_PENALTY * len(flags))
    if result.verdict.lower() != "skip" and learned.get("counts") and not job.force:
        said = " ".join(w.w for w in transcript.words if start - 0.1 <= w.start <= end)
        tags = await tag_clip(cfg, db, result.what_happens, said, job.snapshot_path, start, end, cache_dir=cache_dir)
        points, because = taste_points(tags, learned["counts"])
        if points:
            score = max(0.0, min(100.0, score + points))
            result.reason += f" [your taste {points:+.0f}: {because}]"
    if testing:
        result.reason += " [judged without your taste, to test it]"
    rejected = result.verdict.lower() == "skip" or score < s.rank.min_score_to_render
    if rejected and result.verdict.lower() != "skip":
        result.reason = f"score {score:.0f}, needs {s.rank.min_score_to_render:.0f}. {result.reason}"
    judgment = Judgment(result, score, rejected, start, end, window_reason, flags, transcript, info, timings,
                        ctx.usage, testing)
    _record_judgment(db, job, ctx.usage, judgment)
    return judgment


_made: dict[str, list[tuple[float, float]]] = {}      # stream -> wall-clock ranges already clipped


def _stream(job: MomentJob) -> str:
    """Which recording a job is from. Moments are only compared within one."""
    return f"{job.platform}:{job.handle}:{job.run}"


def _already_clipped(job: MomentJob, t0: float, t1: float) -> bool:
    """True when at least half of t0..t1 (or of an earlier clip) is in an earlier clip."""
    return any(min(t1, b) - max(t0, a) >= 0.5 * min(t1 - t0, b - a)
               for a, b in _made.get(_stream(job), []))


def remember_clips(db: Database, hours: float = 2) -> None:
    """After a restart: which parts of a stream recent clips already show."""
    for row in db.query("SELECT c.job_json, k.start_s, k.end_s FROM candidates c JOIN clips k ON k.id = c.clip_id "
                        "WHERE c.source = 'live' AND c.job_json IS NOT NULL AND c.created_at > ?", (time.time() - hours * 3600,)):
        if row.get("job"):
            job = MomentJob.from_json(row["job"])
            origin = job.moment_ts - job.peak_offset_s
            _made.setdefault(_stream(job), []).append((origin + row["start_s"], origin + row["end_s"]))


def _duplicate(job: MomentJob, db: Database) -> None:
    """Close a moment that an earlier clip already shows."""
    log.info("SKIP %s: an earlier clip already shows this moment", job.streamer)
    if job.moment_id:
        db.update("moments", job.moment_id, status="discarded")
    if job.candidate_id:
        db.update("candidates", job.candidate_id, step="duplicate")


async def process_moment(job: MomentJob, cfg: Config, db: Database) -> dict | None:
    """Returns the saved clip row, or None when the clip scored too low to render.
    Raises NotJudged when the AI editor gave no verdict; nothing is rendered then,
    not even for a forced job."""
    s = cfg.settings
    peak = job.moment_ts if job.footage_ts is None else job.footage_ts
    if not job.force and _already_clipped(job, peak - 1, peak + 1):
        _duplicate(job, db)         # before paying for the AI
        return None
    j = await judge_moment(job, cfg, db)
    result, score, start, end, window_reason = j.result, j.score, j.start, j.end, j.window_reason
    if j.rejected and not job.force:
        log.info("SKIP %s: score %.0f (%s) | %s | %s", job.streamer, score, result.verdict,
                 result.what_happens or "-", result.reason)
        if job.moment_id:
            db.update("moments", job.moment_id, status="discarded")
        return None
    if not result.title:
        result.title = f"{job.streamer} clip"

    payoff = pick_payoff(result.payoff_s, job.peak_offset_s, start, end)

    # Candidates can be seconds apart, so the editor may pick the same footage twice.
    origin = peak - job.peak_offset_s
    cut = (origin + start, origin + end)
    if not job.force and _already_clipped(job, *cut):
        _duplicate(job, db)
        return None
    made = _made.setdefault(_stream(job), [])
    made[:] = [r for r in made if r[1] > cut[0] - 3600] + [cut]      # claimed now: two workers run at once
    try:
        return await _render_moment(job, cfg, db, j, start, end, payoff, window_reason)
    except BaseException:
        made.remove(cut)            # a failed or cancelled render must not block the next try
        raise


def _editor_framing(result) -> str:
    """The judge's "full" or "center", used when there is no framing note. Only an editor that saw the frames counts."""
    framing = (getattr(result, "framing", "") or "").lower()
    return framing if getattr(result, "source", "") == "llm+frames" and framing in ("full", "center") else ""


async def _render_moment(job: MomentJob, cfg: Config, db: Database, j: Judgment, start: float, end: float,
                         payoff: float, window_reason: str) -> dict | None:
    """Steps after the AI said yes: words, framing, edit, render, post texts, and the row in `clips`."""
    s, result, score = cfg.settings, j.result, j.score
    transcript, info, timings, flags = j.transcript, j.info, j.timings, j.flags
    t = time.time()
    out_dir = cfg.path("clips", f"{_slug(job.handle)}_{int(job.moment_ts)}")
    # Corrected once, here: the posts, the captions and any later re-render use the same words.
    transcript = Transcript(fix_names(transcript.words, known_names(
        cfg, streamer=job.streamer, stream_title=job.stream_title, category=job.category)), transcript.language)
    said = " ".join(w.w for w in transcript.words if start - 0.1 <= w.start <= end)
    note = await look.look(cfg, db, video=job.snapshot_path, start=start, end=end, payoff=payoff,
                           what_happens=result.what_happens, said=said, work=out_dir)
    plan = await build_edit(job.snapshot_path, start, end, transcript.words, payoff, cfg, note)
    words = await package.write(
        cfg, db, streamer=job.streamer, category=job.category, stream_title=job.stream_title, kind=result.category,
        what_happens=result.what_happens, before=" ".join(job.context_lines),
        said=said,
        fallback={"hook": result.hook_text, "title": result.title, "hashtags": result.hashtags})
    made = await asyncio.to_thread(
        compose, job.snapshot_path, start, end, transcript.words, plan, cfg, out_path=out_dir / "clip.mp4",
        hook=words["hook"], context=result.context_text, note=note, editor=_editor_framing(result),
        seed=f"{job.handle}{int(job.moment_ts)}", info=info)
    rendered, plan, framing = made.rendered, made.plan, made.framing
    flags = flags + made.problems + words["flags"]
    timings["render"] = round(time.time() - t, 2)
    timings["total_since_moment"] = round(time.time() - job.moment_ts, 1)

    clip_id = db.insert(
        "clips", moment_id=job.moment_id, streamer=job.streamer, platform=job.platform,
        handle=job.handle, category=job.category, snapshot_path=str(job.snapshot_path),
        start_s=start, end_s=end, layout=rendered.layout, file_path=str(rendered.path),
        preview_path=str(rendered.preview_path), transcript_json=transcript.to_json(),
        score=score, clip_type=result.category, title=words["title"], caption=words["caption"],
        tiktok_caption=words["tiktok"],
        title_options_json=result.title_options, hook_text=words["hook"],
        context_text=result.context_text, what_happens=result.what_happens,
        hashtags_json=words["hashtags"], reason=f"{result.reason} [{window_reason}; {result.source}]",
        quality_flags_json=flags, timings_json=timings, moment_ts=job.moment_ts,
        payoff_s=payoff, edit_json=[p.to_dict() for p in plan], signals_json=job.signals,
        no_auto="clipped by hand" if job.force else "judged without your taste" if j.testing else None,
        content_box_json=list(framing.content), framing=f"{'full' if framing.full else 'crop'} ({framing.by})",
        look_json={"note": note, "problems": made.problems, **framing.to_dict()})
    if job.moment_id:
        db.update("moments", job.moment_id, status="rendered")
    if job.candidate_id:
        db.update("candidates", job.candidate_id, step="rendered", clip_id=clip_id)
    log.info("clip %d ready: %s | score %.0f | %s | %.1fs after edits (%d pieces) | %.0fs after the moment",
             clip_id, words["title"], score, rendered.layout, rendered.duration, len(plan),
             timings["total_since_moment"])
    return db.get("clips", clip_id)


async def rerender(clip: dict, cfg: Config, db: Database, *, start: float | None = None,
                   end: float | None = None, layout: str | None = None,
                   hook_text: str | None = None, title: str | None = None,
                   start_delta: float = 0.0, end_delta: float = 0.0) -> dict:
    """Render a clip again with a new trim, layout or hook (the Discord buttons).

    One re-render per clip at a time: a second button press waits for the
    first to finish, then works from its result.
    """
    lock = _rerender_locks.setdefault(clip["id"], asyncio.Lock())
    async with lock:
        clip = db.get("clips", clip["id"]) or clip
        # Deltas apply to the clip as it is now, after any earlier press.
        if start_delta:
            start = min(clip["start_s"] + start_delta, clip["end_s"] - 5)
        if end_delta:
            end = max(clip["end_s"] + end_delta, clip["start_s"] + 5)
        return await _rerender(clip, cfg, db, start=start, end=end, layout=layout,
                               hook_text=hook_text, title=title)


_rerender_locks: dict[int, asyncio.Lock] = {}


async def finish_rerender(clip_id: int) -> None:
    """Wait for a re-render that is under way, if there is one."""
    if lock := _rerender_locks.get(clip_id):
        async with lock:
            pass


async def _rerender(clip: dict, cfg: Config, db: Database, *, start: float | None = None,
                    end: float | None = None, layout: str | None = None,
                    hook_text: str | None = None, title: str | None = None) -> dict:
    """Make a clip again with new times, layout or text. Called by `rerender`, which holds the lock."""
    snapshot = Path(clip["snapshot_path"])
    info = await asyncio.to_thread(ff.probe, snapshot)
    snapshot_dur = info["duration"]
    start = max(0.0, clip["start_s"] if start is None else start)
    end = min(snapshot_dur, clip["end_s"] if end is None else end)
    words = [Word(w["w"], w["start"], w["end"], w.get("prob", 1.0)) for w in (clip.get("transcript") or [])]
    hook = clip["hook_text"] if hook_text is None else hook_text
    before = clip.get("look") or {}
    note = before.get("note")
    payoff = clip.get("payoff_s")
    payoff = payoff if payoff is not None and start + 0.5 < payoff < end - 0.3 else None
    if start == clip["start_s"] and end == clip["end_s"] and pieces_from_json(clip.get("edit")):
        plan, same = pieces_from_json(clip.get("edit")), True      # same trim: keep the same edit
    else:
        plan = await build_edit(snapshot, start, end, words, payoff, cfg, note)
        same = False
    made = await asyncio.to_thread(
        compose, snapshot, start, end, words, plan, cfg, out_path=Path(clip["file_path"]), hook=hook,
        context=clip.get("context_text") or "", note=note, layout=layout or clip["layout"],
        seed=f"{clip['handle']}{int(clip['moment_ts'] or 0)}", info=info, beats=not same)
    rendered, plan = made.rendered, made.plan
    db.update("clips", clip["id"], start_s=start, end_s=end, layout=rendered.layout, hook_text=hook,
              title=title or clip["title"], edit_json=[p.to_dict() for p in plan],
              content_box_json=list(made.framing.content),
              framing=f"{'full' if made.framing.full else 'crop'} ({made.framing.by})",
              look_json={"note": note, "problems": made.problems, **made.framing.to_dict()},
              quality_flags_json=[f for f in clip.get("quality_flags") or [] if f not in before.get("problems", [])]
              + made.problems)
    return db.get("clips", clip["id"])
