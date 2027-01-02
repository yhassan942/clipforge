"""Runs everything: the watcher, one session per live channel, the clip
workers, the Discord bot and disk cleanup.

Every part runs as its own task and is restarted if it crashes, so one
failing channel or API never stops the others.
"""
from __future__ import annotations

import asyncio
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .capture.session import ChannelSession
from .config import ROOT, Config
from .db import Database
from .measure.testset import keep_decided
from .pipeline.process import MomentJob, finish_rerender, process_moment, remember_clips
from .pipeline.rank import NotJudged
from .pipeline.taste import learn
from .posting.bundle import make_bundle
from .posting.queue import NAMES, UPLOADERS, Posting
from .render.longcut import build_longcut
from .review.discord_bot import ApprovalBot, run_bot
from .util.log import get_logger
from .watch.live import LiveWatcher, pick_slots

log = get_logger("supervisor")
POLL_SECONDS = 20
POSTING_POLL_S = 5
EDITOR_ALERT_GAP_S = 30 * 60     # a flapping API must not flood Discord


class Supervisor:
    """The whole running app. Everything else is started from here."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.db = Database(cfg.path("clipforge.db"))
        self.watcher = LiveWatcher(cfg)
        self.sessions: dict[str, ChannelSession] = {}
        self.discovered_since: dict[str, float] = {}
        self.queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.posting = Posting(cfg, self.db)
        self.bot = ApprovalBot(cfg, self.db, self)
        self._seq = 0
        self._background: set[asyncio.Task] = set()
        # What happened to every candidate today, so nothing disappears silently.
        self.stats: Counter = Counter()
        self.busy = 0
        self._editor_down = False
        self._editor_alert_at = 0.0

    async def submit(self, job: MomentJob) -> None:
        """Put a moment in line for a worker."""
        # Lower number = processed first: best tier, then biggest moment.
        self._seq += 1
        await self.queue.put((job.tier * 100 - job.hype_peak, self._seq, job))

    def spawn(self, coro) -> None:
        """Run a one-off job in the background. The set keeps a reference so
        the task is not garbage-collected before it finishes."""
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def approve_clip(self, clip_id: int, by: str) -> bool:
        """The one place a clip becomes approved, from Discord or the dashboard.
        Returns False if it was already handled."""
        await finish_rerender(clip_id)      # a trim tapped just before must be in the posted file
        if not self.posting.approve(clip_id, by):
            return False
        await self.bot.mark(clip_id, "Approved")
        self.spawn(self._deliver(clip_id))
        self.spawn(learn(self.cfg, self.db))
        return True

    async def reject_clip(self, clip_id: int, reason: str = "", note: str = "") -> bool:
        """`reason` is one of REJECT_REASONS, `note` the owner's own words."""
        if not self.posting.reject(clip_id, reason, " ".join(note.split())[:500]):
            return False
        await self.bot.mark(clip_id, f"Rejected: {reason}" if reason else "Rejected")
        for post in self.db.query("SELECT * FROM posts WHERE clip_id = ? AND status = 'posted' AND told = 1", (clip_id,)):
            self.spawn(self.bot.notify(f"Clip {clip_id} is already on {NAMES[post['platform']]}. "
                                       f"Remove it here: {self.posting.manage_link(post)}"))
        self.spawn(learn(self.cfg, self.db))
        return True

    def add_note(self, clip_id: int, note: str) -> bool:
        """The owner's own words about a clip they already rejected."""
        note = " ".join(note.split())[:500]
        if not note or self.db.write(("UPDATE clips SET reject_note = ? WHERE id = ? AND approval_status = 'rejected'",
                                      (note, clip_id))) != 1:
            return False
        self.spawn(learn(self.cfg, self.db))
        return True

    async def _deliver(self, clip_id: int) -> None:
        """After approval: build the bundle and send the owner what is left to post
        by hand, in the Discord channel. The uploads themselves wait in the posting queue."""
        clip = self.db.get("clips", clip_id)
        if not clip or not clip.get("approved_by"):
            return
        try:
            bundle = await asyncio.to_thread(make_bundle, clip, self.cfg)
            posts = self.db.query("SELECT * FROM posts WHERE clip_id = ?", (clip_id,))
            await self.bot.send_bundle(clip, bundle, [p for p in posts if p["status"] == "bundle_pending"],
                                       [p for p in posts if p["status"] in ("queued", "uploading", "needs_login", "processing", "unconfirmed", "posted")])
        except Exception as exc:
            log.exception("delivery failed for clip %d: %s", clip_id, exc)
            if not await self.bot.notify(f"Could not send you clip {clip_id}: {exc}.\n"
                                         f"Next step: post it by hand, the file is at `{clip['file_path']}`."):
                return                          # Discord is down: the next start tries again
        self.db.write(("UPDATE posts SET status = 'manual_pending' WHERE clip_id = ? AND status = 'bundle_pending'", (clip_id,)))

    async def _posting_loop(self, platform: str) -> None:
        """One post at a time per platform. The upload runs in a thread."""
        self.posting.recover(platform)
        while True:
            await asyncio.to_thread(self.posting.check_one, platform)
            await asyncio.to_thread(self.posting.run_one, platform)
            await asyncio.sleep(POSTING_POLL_S)

    async def _news_loop(self) -> None:
        """Tell the owner how posts went. Kept apart from posting, so Discord
        being down cannot hold up an upload, and nothing is lost until it is back."""
        while True:
            for post_id, text in self.posting.news():
                status = self.db.get("posts", post_id)["status"]
                if await self.bot.notify(text):
                    self.posting.told(post_id, status)
            await asyncio.sleep(POSTING_POLL_S)

    def expire_old(self) -> list[int]:
        """Clips the owner did not answer in time. Auto-posted ones stay open:
        their answer is still wanted."""
        cutoff = time.time() - self.cfg.settings.approval.expire_minutes * 60
        old = [r["id"] for r in self.db.query(
            "SELECT id FROM clips WHERE approval_status = 'pending' AND discord_message_id IS NOT NULL "
            "AND COALESCE(auto_post, 0) = 0 AND created_at < ?", (cutoff,))]
        return [i for i in old if self.db.write(
            ("UPDATE clips SET approval_status = 'expired' WHERE id = ? AND approval_status = 'pending'", (i,)))]

    async def _expiry_loop(self) -> None:
        """Every minute: close clips nobody decided on in time."""
        while True:
            for clip_id in self.expire_old():
                await self.bot.mark(clip_id, "Expired")
            await asyncio.sleep(60)

    async def _show(self, clip: dict) -> None:
        """Send a new clip to the owner, and queue it when it may post by itself."""
        targets = self.posting.auto_targets(clip)
        if targets:
            self.db.update("clips", clip["id"], auto_post=1)
            clip = self.db.get("clips", clip["id"])
        await self.bot.post_clip(clip)          # first, so nothing is posted that the owner was not sent
        if targets and self.posting.auto:       # it may have been switched off meanwhile
            self.posting.add_auto(clip["id"], targets)

    async def _make_longcut(self, streamer: str) -> None:
        """Answer `!longcut`."""
        clip = await asyncio.to_thread(build_longcut, streamer, self.cfg, self.db)
        if clip:
            await self.bot.post_clip(clip)
        else:
            await self.bot.notify(f"Not enough clips of {streamer} in the last 24 hours for a 61 second cut.")

    async def _guard(self, name: str, factory) -> None:
        """Run a long-lived task forever, restarting it with a delay if it crashes."""
        while True:
            try:
                await factory()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("%s crashed: %s; restarting in 10s", name, exc)
                self.db.event(name, "error", str(exc))
                await asyncio.sleep(10)

    async def _watch_loop(self) -> None:
        """Start and stop sessions as streams go live and end."""
        w = self.cfg.settings.workers
        d = self.cfg.discovery
        while True:
            priority = await self.watcher.priority_live()
            candidates = await self.watcher.discover()
            wanted = pick_slots(priority, candidates, self.discovered_since,
                                max_channels=w.max_concurrent_channels,
                                max_discovered=d.max_discovered_slots,
                                min_hold_s=d.min_hold_minutes * 60, now=time.time())
            wanted_keys = {s.key for s in wanted}
            for key in [k for k in self.sessions if k not in wanted_keys]:
                await self.sessions.pop(key).stop()
                self.discovered_since.pop(key, None)
            for status in wanted:
                if status.key in self.sessions:
                    # Keep title and category fresh for the ranking prompt.
                    self.sessions[status.key].status.title = status.title
                    self.sessions[status.key].status.category = status.category
                    continue
                try:
                    session = ChannelSession(status, self.cfg, self.db, self.submit,
                                             twitch=self.watcher.twitch, stats=self.stats)
                    session.start()
                    self.sessions[status.key] = session
                    if status.discovered:
                        self.discovered_since[status.key] = time.time()
                    await self.bot.notify(f"Now watching **{status.streamer}** on {status.platform} "
                                          f"({status.viewers:,} viewers): {status.title[:80]}")
                except Exception as exc:
                    log.error("could not start session for %s: %s", status.key, exc)
            await asyncio.sleep(POLL_SECONDS)

    async def resume(self) -> int:
        """Pick up what was waiting when the app last stopped. Moments still fresh
        enough go back in the queue, the rest are marked as lost, so the numbers stay
        honest. Finished clips the owner was never sent are sent now."""
        now, p, found = time.time(), self.cfg.settings.pipeline, 0
        self.db.write(("UPDATE sessions SET status = 'interrupted' WHERE status = 'live'", ()))
        remember_clips(self.db)
        for row in self.db.query("SELECT * FROM candidates WHERE source = 'live' AND step IN ('queued', 'held', 'judged') ORDER BY id"):
            made = self.db.query("SELECT id FROM clips WHERE moment_id = ?", (row["moment_id"],)) if row["moment_id"] else []
            if made:
                self.db.update("candidates", row["id"], step="rendered", clip_id=made[0]["id"])
                continue
            job = MomentJob.from_json(row["job"]) if row.get("job") else None
            if job and now - job.moment_ts <= p.resume_minutes * 60 and job.snapshot_path.is_file():
                job.max_age_minutes = p.resume_minutes
                self.db.update("candidates", row["id"], step="queued")
                await self.submit(job)
                found += 1
                continue
            self.db.update("candidates", row["id"], step="lost", reason="the app stopped before it was done")
            if row["moment_id"]:
                self.db.update("moments", row["moment_id"], status="expired")
        if found:
            log.info("resumed %d moment(s) that were waiting when ClipForge last stopped", found)
        since = now - self.cfg.settings.approval.expire_minutes * 60
        for clip in self.db.query("SELECT * FROM clips WHERE approval_status = 'pending' AND discord_message_id IS NULL "
                                  "AND created_at > ? ORDER BY id", (since,)):
            if self.bot.enabled and Path(clip["preview_path"]).is_file():
                self.spawn(self._show(clip))
        return found

    def _drop(self, job: MomentJob, step: str, why: str) -> None:
        """Write down at which step a moment ended, and why."""
        if job.candidate_id:
            self.db.update("candidates", job.candidate_id, step=step, reason=why[:500])

    def _hold(self, job: MomentJob, why: str) -> None:
        """The AI gave no verdict: try again later, until the moment is stale.
        Forced jobs expire too, or they would retry forever."""
        p = self.cfg.settings.pipeline
        if not self._editor_down:
            self._editor_down = True
            if time.time() - self._editor_alert_at > EDITOR_ALERT_GAP_S:
                self._editor_alert_at = time.time()
                self.spawn(self.bot.notify(
                    f"The AI editor is not answering: {why[:300]}. Moments are held and retried for up to "
                    f"{p.max_job_age_minutes} minutes. Nothing is rendered until it answers."))
        if time.time() + p.hold_retry_s - job.moment_ts > (job.max_age_minutes or p.max_job_age_minutes) * 60:
            self.stats["dropped_unjudged"] += 1
            log.warning("dropped a %s moment: never judged before it went stale (%s)", job.streamer, why)
            self.db.event("editor", "warning", f"{job.streamer}: dropped unjudged: {why}")
            if job.moment_id:
                self.db.update("moments", job.moment_id, status="expired")
            self._drop(job, "unjudged", why)
            return
        self.stats["held"] += 1
        log.warning("holding a %s moment, retry in %.0fs: %s", job.streamer, p.hold_retry_s, why)
        if job.moment_id:
            self.db.update("moments", job.moment_id, status="held")
        self._drop(job, "held", why)

        async def resubmit() -> None:
            await asyncio.sleep(p.hold_retry_s)
            await self.submit(job)
        self.spawn(resubmit())

    async def _worker(self) -> None:
        """Take one moment at a time from the line and make a clip of it. Several run at once."""
        p = self.cfg.settings.pipeline
        while True:
            _, _, job = await self.queue.get()
            self.busy += 1
            try:
                age = time.time() - job.moment_ts
                if age > (job.max_age_minutes or p.max_job_age_minutes) * 60 and not job.force:
                    # Too late to be first with it. Say so instead of dropping it silently.
                    self.stats["dropped_stale"] += 1
                    log.warning("dropped a %s moment: it waited %.0f min in the queue (limit %d). "
                                "The machine is falling behind; watch fewer channels (workers.max_concurrent_channels).",
                                job.streamer, age / 60, p.max_job_age_minutes)
                    self.db.event("worker", "warning", f"{job.streamer}: dropped, {age / 60:.0f} min old")
                    if job.moment_id:
                        self.db.update("moments", job.moment_id, status="expired")
                    self._drop(job, "stale", f"waited {age / 60:.0f} min in the queue")
                    continue
                clip = await asyncio.wait_for(process_moment(job, self.cfg, self.db), p.job_timeout_s)
                if self._editor_down:
                    self._editor_down = False
                    log.info("the AI editor is answering again")
                if clip:
                    self.stats["rendered"] += 1
                    await self._show(clip)
                else:
                    self.stats["editor_skipped"] += 1
            except NotJudged as exc:
                self._hold(job, str(exc))
            except asyncio.TimeoutError:
                self.stats["timed_out"] += 1
                log.error("clip job for %s took over %ds and was abandoned", job.streamer, p.job_timeout_s)
                self.db.event("worker", "error", f"{job.streamer}: timed out")
                self._drop(job, "timed_out", f"took over {p.job_timeout_s}s")
            except Exception as exc:
                self.stats["failed"] += 1
                log.exception("clip job failed for %s: %s", job.streamer, exc)
                self.db.event("worker", "error", f"{job.streamer}: {exc}")
                self._drop(job, "failed", f"{type(exc).__name__}: {exc}")
            finally:
                self.busy -= 1
                self.queue.task_done()

    def pipeline_summary(self) -> str:
        """What happened to all moments since the start, as one line."""
        st = self.stats
        return (f"Candidates {st['candidates']} (from viewer clips {st['viewer_clip_triggers']}) · "
                f"no evidence {st['no_evidence']} · same moment {st['same_moment']} · "
                f"editor skipped {st['editor_skipped']} · rendered {st['rendered']} · "
                f"dropped (stale) {st['dropped_stale']} · held for the AI {st['held']} · "
                f"never judged {st['dropped_unjudged']} · failed {st['failed']} · timed out {st['timed_out']}")

    async def _cleanup_loop(self) -> None:
        """Keep disk use under the cap: old snapshots, rejected clips, dead buffers."""
        st = self.cfg.settings.storage
        while True:
            try:
                if st.keep_decided:         # before the footage of those clips is deleted
                    await asyncio.to_thread(keep_decided, self.cfg, self.db)
                await asyncio.to_thread(cleanup_disk, self.cfg, {str(s.dir) for s in self.sessions.values()},
                                        self.posting.keep_files() | self._waiting_footage())
                free_gb = shutil.disk_usage(ROOT).free / 1e9
                if free_gb < st.min_free_gb_alert:
                    await self.bot.notify(f"Low disk space: {free_gb:.0f} GB free.")
            except Exception as exc:
                log.warning("cleanup failed: %s", exc)
            await asyncio.sleep(600)

    def _waiting_footage(self) -> set[str]:
        """Footage of clips the owner has not answered yet: a new trim needs it, and
        after the answer it becomes a test case."""
        return {r["snapshot_path"] for r in self.db.query(
            "SELECT snapshot_path FROM clips WHERE approval_status = 'pending' AND snapshot_path IS NOT NULL")}

    async def _dashboard(self) -> None:
        """Run the web page beside everything else."""
        from .review.dashboard import serve

        port = self.cfg.settings.publish.dashboard_port
        log.info("dashboard at http://127.0.0.1:%d", port)
        await serve(self, port)

    async def handle_command(self, command: str, arg: str) -> str:
        """Discord commands. The last line of this method lists them."""
        def match(session: ChannelSession) -> bool:
            return not arg or arg.lower() in (session.status.streamer.lower(), session.status.handle.lower())

        if command == "status":
            lines = [s.summary() for s in self.sessions.values()] or ["No streams being watched right now."]
            lines.append(f"Queue: {self.queue.qsize()} waiting, {self.busy} working · "
                         f"LLM spend today: ${self.db.llm_cost_today():.3f}")
            lines.append(self.pipeline_summary())
            return "\n".join(lines)
        if command == "clip":
            hits = [s for s in self.sessions.values() if arg and match(s)]
            if not hits:
                return "Usage: `!clip <streamer>` (must be a stream being watched)."
            self.spawn(hits[0].manual_clip())
            return f"Clipping the last 40 seconds of {hits[0].status.streamer}."
        if command in ("pause", "resume") and arg.lower() == "posting":
            self.posting.pause(command == "pause")
            if command == "resume":
                return "Posting is on again. " + self.posting.summary()
            busy = any(r["status"] == "uploading" for r in self.posting.rows())
            return ("Posting is paused on every platform. " + ("The upload running now stops at its next step. " if busy else "")
                    + "Waiting posts are kept. `!resume posting` continues.")
        if command == "autopost":
            if arg.lower() in ("on", "off"):
                self.posting.set_auto(arg.lower() == "on")
            return self.posting.summary() + "\nSwitch with `!autopost on` or `!autopost off`."
        if command == "posts":
            word, _, number = arg.partition(" ")
            if word.lower() == "retry":
                ok = number.strip().isdigit() and self.posting.retry(int(number))
                return f"Post {number.strip()} is back in the queue." if ok else "Usage: `!posts retry <number>`, for a failed post."
            if word.lower() in ("confirm", "repost"):
                there = word.lower() == "confirm"
                if not (number.strip().isdigit() and self.posting.settle(int(number), there)):
                    return f"Usage: `!posts {word.lower()} <number>`, for an unconfirmed post."
                return f"Post {number.strip()} is " + ("marked as online." if there else "back in the queue.")
            lines = [f"{r['id']}. {r['platform']}, clip {r['clip_id']}{' (auto)' if r['auto'] else ''}: {r['note']} · {(r['title'] or '')[:50]}"
                     for r in self.posting.rows()]
            return self.posting.summary() + "\n" + ("\n".join(lines) or "No posts yet.")
        if command in ("pause", "resume"):
            hits = [s for s in self.sessions.values() if match(s)]
            for s in hits:
                s.detector.paused = command == "pause"
            return f"{command.title()}d detection on {len(hits)} stream(s)."
        if command == "longcut":
            if not arg:
                return "Usage: `!longcut <streamer name>`"
            self.spawn(self._make_longcut(arg))
            return f"Building a 61 to 90 second cut of {arg}'s best clips."
        if command == "top":
            rows = self.db.query("SELECT id, title, score, approval_status FROM clips WHERE created_at > ? "
                                 "ORDER BY score DESC LIMIT 8", (time.time() - 86400,))
            return "\n".join(f"[{r['score']:.0f}] {r['title']} ({r['approval_status']})" for r in rows) or "No clips yet."
        return ("Commands: `!status`, `!clip <streamer>`, `!longcut <streamer>`, `!top`, "
                "`!pause [streamer]`, `!resume [streamer]`, `!posts`, `!autopost on|off`, "
                "`!pause posting`, `!resume posting`")

    async def run(self) -> None:
        """Start everything and keep it going until the app is stopped."""
        workers = max(2, self.cfg.settings.workers.max_concurrent_nvenc)
        loop = asyncio.get_running_loop()
        # Every ffmpeg call, transcription and file operation runs in a
        # thread. Python's default pool (about 16 threads on this CPU) ran
        # out with several streams open, and then everything waited.
        loop.set_default_executor(ThreadPoolExecutor(max_workers=self.cfg.settings.pipeline.thread_pool,
                                                     thread_name_prefix="clipforge"))
        default_handler = loop.get_exception_handler() or (lambda l, ctx: l.default_exception_handler(ctx))

        def quiet_handler(l, ctx):
            """Leave harmless network errors out of the log."""
            # Windows reports every dropped network connection as an error
            # here. The clients reconnect by themselves, so it is only noise.
            if isinstance(ctx.get("exception"), (ConnectionResetError, ConnectionAbortedError)):
                return
            default_handler(l, ctx)

        loop.set_exception_handler(quiet_handler)
        tasks = [asyncio.create_task(self._guard("watcher", self._watch_loop)),
                 asyncio.create_task(self._guard("cleanup", self._cleanup_loop)),
                 asyncio.create_task(self._guard("discord", lambda: run_bot(self.bot))),
                 asyncio.create_task(self._guard("dashboard", self._dashboard)),
                 asyncio.create_task(self._guard("expiry", self._expiry_loop)),
                 asyncio.create_task(self._guard("posting news", self._news_loop))]
        tasks += [asyncio.create_task(self._guard(f"posting {p}", lambda p=p: self._posting_loop(p))) for p in UPLOADERS]
        await self.resume()
        for row in self.db.query("SELECT DISTINCT clip_id FROM posts WHERE status = 'bundle_pending'"):
            self.spawn(self._deliver(row["clip_id"]))       # approved, but stopped before it was sent
        tasks += [asyncio.create_task(self._guard(f"worker{i}", self._worker)) for i in range(workers)]
        self.spawn(learn(self.cfg, self.db))        # catch up on choices made while it was off
        log.info("ClipForge running (profile %s, up to %d channels)",
                 self.cfg.settings.hardware_profile, self.cfg.settings.workers.max_concurrent_channels)
        try:
            await asyncio.gather(*tasks)
        finally:
            self.posting.stopping.set()         # a running upload stops at its next step and goes on after a restart
            for session in list(self.sessions.values()):
                await session.stop()
            await self.bot.close()


def _dir_size(path: Path) -> int:
    """Bytes in a folder."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def cleanup_disk(cfg: Config, active_buffer_dirs: set[str], keep: set[str] = frozenset()) -> None:
    """Delete, oldest first: buffers of ended sessions (after 2 hours),
    snapshots (after 24 hours) and clips (after 14 days). Then, if still over
    the cap, keep deleting the oldest snapshots and clips. Folders in `keep`
    (clips still waiting to be posted) are left alone."""
    now = time.time()
    data = cfg.path()
    rules = [("buffers", 2 * 3600), ("snapshots", 24 * 3600), ("clips", 14 * 86400), ("outbox", 14 * 86400)]
    for name, max_age in rules:
        folder = data / name
        if not folder.exists():
            continue
        for entry in folder.iterdir():
            if str(entry) in active_buffer_dirs or str(entry) in keep:
                continue
            if now - entry.stat().st_mtime > max_age:
                shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink(missing_ok=True)

    # Only what the live app makes counts. Test footage and archives in the same
    # folder are not ours to make room for by deleting clips.
    def used() -> int:
        """Bytes in all the folders that may be cleaned."""
        return sum(_dir_size(data / name) for name, _ in rules if (data / name).exists())

    cap = cfg.settings.storage.max_total_gb * 1e9
    if used() <= cap:
        return
    victims = sorted([e for n in ("snapshots", "clips") if (data / n).exists() for e in (data / n).iterdir()
                      if str(e) not in keep],
                     key=lambda e: e.stat().st_mtime)
    for entry in victims:
        shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink(missing_ok=True)
        if used() <= cap * 0.9:
            break
