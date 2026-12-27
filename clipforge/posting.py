"""The posting queue and the rules for posting without the owner.

Every post is a row in the `posts` table, so a restart loses nothing:

    queued -> uploading -> posted
                        -> queued again (try later, paused, or restarted)
                        -> needs_login (continues once the account is connected again)
                        -> failed (handed back to the owner)
    cancelled: the owner rejected the clip or left auto-post mode first

One thread per platform takes one post at a time. The outcome is written here in
that same thread, so stopping the app cannot separate an upload from its record.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import ModuleType

from . import instagram, youtube
from .config import Config
from .db import Database
from .publish import Halted, PostError, build_caption
from .util.log import get_logger

log = get_logger("posting")
UPLOADERS: dict[str, ModuleType] = {"youtube": youtube, "instagram": instagram}
MANUAL = ["tiktok", "facebook", "x"]        # always posted by hand
NAMES = {"youtube": "YouTube", "tiktok": "TikTok", "instagram": "Instagram", "facebook": "Facebook", "x": "X"}
RETRY_S = [120, 600, 3600]                  # wait after the first, second and later failed tries
LIMIT_WAIT_S = 6 * 3600                     # wait after a platform says its limit is used up
WAITING = "('queued', 'uploading', 'needs_login')"
# Waiting and certainly not online yet. When the last step was sent but not
# answered, the uploader asks the platform before the post may be dropped.
DROPPABLE = "status IN ('queued', 'needs_login') AND COALESCE(state_json, '') NOT LIKE '%last_part%'"


class Posting:
    def __init__(self, cfg: Config, db: Database):
        self.cfg, self.db = cfg, db
        self.stopping = threading.Event()

    # Switches

    @property
    def auto(self) -> bool:
        return self.db.switch("post_mode", "ask") == "auto"

    def set_auto(self, on: bool) -> None:
        """Going back to "Ask me" also drops auto-posts that have not gone out."""
        self.db.set_switch("post_mode", "auto" if on else "ask")
        if not on:
            self.db.write((f"UPDATE posts SET status = 'cancelled' WHERE auto = 1 AND {DROPPABLE}", ()))

    @property
    def paused(self) -> bool:
        return self.db.switch("posting_paused") == "1"

    def pause(self, on: bool) -> None:
        self.db.set_switch("posting_paused", "1" if on else "")

    # May this clip post without the owner?

    def record(self) -> dict:
        """The owner's last decisions on clips at or above the auto-post score,
        and whether they allow public auto-posts."""
        p = self.cfg.settings.publish
        rows = self.db.query(
            "SELECT approval_status FROM clips WHERE kind = 'short' AND score >= ? "
            "AND approval_status IN ('approved', 'rejected') "
            "ORDER BY COALESCE(decided_at, approved_at, created_at) DESC, id DESC LIMIT ?",
            (p.auto_min_score, p.auto_window))
        yes, of = sum(r["approval_status"] == "approved" for r in rows), len(rows)
        # Remembers the score it was earned at: lowering the score starts over.
        earned = self.db.switch("auto_public")
        public = bool(earned) and p.auto_min_score >= float(earned)
        if public and yes < p.auto_floor * of:
            public = False
        elif not public and of >= p.auto_window and yes >= p.auto_needed:
            public = True
        value = (earned if earned and p.auto_min_score >= float(earned) else str(p.auto_min_score)) if public else ""
        if value != earned:
            self.db.set_switch("auto_public", value)
        return {"approved": yes, "of": of, "needed": p.auto_needed, "window": p.auto_window, "public": public}

    def _on(self, platform: str) -> bool:
        return getattr(self.cfg.settings.publish, f"{platform}_auto") and UPLOADERS[platform].is_connected()

    def auto_targets(self, clip: dict) -> list[str]:
        """Platforms this new clip may go to without asking. Empty: ask the owner."""
        if (not self.auto or clip.get("kind") == "longcut" or clip.get("no_auto") or clip.get("quality_flags")
                or (clip.get("score") or 0) < self.cfg.settings.publish.auto_min_score):
            return []
        public = self.record()["public"]        # Instagram has no private option
        return [p for p in UPLOADERS if self._on(p) and (p != "instagram" or public)]

    # Filling the queue

    def add_auto(self, clip_id: int, platforms: list[str]) -> None:
        now = time.time()
        for p in platforms:
            self.db.write(("INSERT OR IGNORE INTO posts (clip_id, platform, status, auto, next_try, created_at) "
                           "SELECT id, ?, 'queued', 1, ?, ? FROM clips WHERE id = ? AND approval_status = 'pending'",
                           (p, now, now, clip_id)))

    def approve(self, clip_id: int, by: str) -> bool:
        """Approve a clip and save everything that has to follow, in one step.
        False when it was already handled, so a double tap posts once."""
        now = time.time()
        steps: list[tuple[str, tuple]] = [
            ("UPDATE clips SET approval_status = 'approved', approved_by = ?, approved_at = ?, decided_at = ? "
             "WHERE id = ? AND approval_status = 'pending'", (by, now, now, clip_id)),
            # A waiting auto-post is now a normal one, with the owner's own privacy setting.
            ("UPDATE posts SET auto = 0 WHERE clip_id = ? AND status IN ('queued', 'needs_login')", (clip_id,))]
        for p in [*UPLOADERS, *MANUAL]:
            status = "queued" if p in UPLOADERS and self._on(p) else "bundle_pending"
            steps.append(("INSERT INTO posts (clip_id, platform, status, next_try, created_at) SELECT ?, ?, ?, ?, ? "
                          "WHERE NOT EXISTS (SELECT 1 FROM posts WHERE clip_id = ? AND platform = ? "
                          "AND status != 'cancelled')", (clip_id, p, status, now, now, clip_id, p)))
        return self.db.write(*steps) == 1

    def reject(self, clip_id: int, reason: str) -> bool:
        return self.db.write(
            ("UPDATE clips SET approval_status = 'rejected', reject_reason = ?, decided_at = ? "
             "WHERE id = ? AND approval_status = 'pending'", (reason, time.time(), clip_id)),
            (f"UPDATE posts SET status = 'cancelled' WHERE clip_id = ? AND {DROPPABLE}", (clip_id,))) == 1

    def retry(self, post_id: int) -> bool:
        """Put a failed post back in the queue, at the owner's request."""
        post = self.db.get("posts", post_id)
        if not post or post["status"] != "failed" or self.db.query(
                "SELECT id FROM posts WHERE clip_id = ? AND platform = ? AND id != ? AND status IN "
                "('queued', 'uploading', 'needs_login', 'posted')", (post["clip_id"], post["platform"], post_id)):
            return False
        return self.db.write(("UPDATE posts SET status = 'queued', tries = 0, next_try = ?, state_json = NULL, "
                              "error = NULL WHERE id = ? AND status = 'failed'", (time.time(), post_id))) == 1

    # Working through it

    def recover(self, platform: str) -> None:
        """After a restart: whatever was uploading goes on where it stopped."""
        self.db.write(("UPDATE posts SET status = 'queued', next_try = ? WHERE platform = ? AND status = 'uploading'",
                       (time.time(), platform)))

    def ready_at(self, platform: str) -> float:
        """When spacing and the daily limit allow the next post."""
        p, now = self.cfg.settings.publish, time.time()
        done = [r["posted_at"] for r in self.db.query(
            "SELECT posted_at FROM posts WHERE platform = ? AND status = 'posted' AND posted_at > ? "
            "ORDER BY posted_at DESC", (platform, now - 86400))]
        last = self.db.query("SELECT MAX(posted_at) AS t FROM posts WHERE platform = ? AND status = 'posted'",
                             (platform,))[0]["t"] or 0
        ready, limit = last + p.spacing_minutes * 60, getattr(p, f"{platform}_daily_limit")
        if limit <= 0:
            return float("inf")
        if len(done) >= limit:
            ready = max(ready, done[limit - 1] + 86400)
        return ready

    def _next(self, platform: str) -> dict | None:
        now, module = time.time(), UPLOADERS[platform]
        if self.paused or self.stopping.is_set() or not module.is_connected():
            return None
        # Connected again since the login failed: those posts can go on.
        self.db.write(("UPDATE posts SET status = 'queued', next_try = ? WHERE platform = ? AND status = 'needs_login' "
                       "AND updated_at < ?", (now, platform, module.TOKEN.stat().st_mtime)))
        if self.ready_at(platform) > now:
            return None
        rows = self.db.query("SELECT * FROM posts WHERE platform = ? AND status = 'queued' AND COALESCE(next_try, 0) <= ? "
                             "ORDER BY COALESCE(state_json, '{}') = '{}', auto, id LIMIT 1", (platform, now))
        if not rows or self.db.write(("UPDATE posts SET status = 'uploading', updated_at = ? "
                                      "WHERE id = ? AND status = 'queued'", (now, rows[0]["id"]))) != 1:
            return None
        return self.db.get("posts", rows[0]["id"])

    def _check(self, post_id: int, clip_id: int) -> None:
        """Called by the uploader between steps."""
        if self.stopping.is_set() or self.paused:
            raise Halted("paused")
        clip, post = self.db.get("clips", clip_id), self.db.get("posts", post_id)
        if clip["approval_status"] == "rejected" or (
                post["auto"] and clip["approval_status"] != "approved" and not self.auto):
            raise Halted("cancelled")

    def run_one(self, platform: str) -> bool:
        """Upload the next post that is due. Blocking; returns False when nothing was."""
        post = self._next(platform)
        if not post:
            return False
        post_id, state = post["id"], post.get("state") or {}
        try:
            clip = self.db.get("clips", post["clip_id"])
            if not clip or not Path(clip["file_path"]).is_file():
                raise PostError("stop", "the video file is gone", "Nothing to do, unless you kept a copy to post by hand.")
            if not state.get("last_part"):
                self._check(post_id, clip["id"])
            privacy = self.cfg.settings.publish.youtube_privacy if platform == "youtube" else "public"
            if post["auto"] and clip["approval_status"] != "approved" and not self.record()["public"]:
                if platform != "youtube" and not state.get("last_part"):
                    raise Halted("cancelled")
                privacy = "private" if platform == "youtube" else privacy
            if state and post["privacy"] != privacy and not state.get("last_part"):
                state = {}                  # that upload was started with another privacy setting
            if state and post["privacy"]:
                privacy = post["privacy"]
            self.db.update("posts", post_id, privacy=privacy, state_json=state)
            done = UPLOADERS[platform].upload(
                clip, build_caption(clip, self.cfg), privacy=privacy, state=state,
                save=lambda s: self.db.update("posts", post_id, state_json=s),
                check=lambda: self._check(post_id, clip["id"]))
        except Halted as exc:
            self._set(post_id, status="cancelled" if str(exc) == "cancelled" else "queued")
        except PostError as exc:
            self._failed(post, exc)
        except Exception as exc:
            log.exception("posting clip %s to %s broke: %s", post["clip_id"], platform, exc)
            self._failed(post, PostError("retry", f"{type(exc).__name__}: {exc}"))
        else:
            self._set(post_id, status="posted", url=done.url, privacy=done.privacy or privacy, error=None,
                      posted_at=time.time(), told=0)
        return True

    def _set(self, post_id: int, **fields) -> None:
        self.db.update("posts", post_id, updated_at=time.time(), **fields)

    def _failed(self, post: dict, exc: PostError) -> None:
        tries = (post["tries"] or 0) + 1
        fields: dict = {"error": f"{' '.join(str(exc).split())}\n{exc.step}", "tries": tries, "told": 0}
        if exc.kind == "login":
            fields.update(status="needs_login", tries=post["tries"] or 0)
        elif exc.kind == "stop" or tries >= self.cfg.settings.publish.max_tries:
            fields.update(status="failed")
        else:
            wait = LIMIT_WAIT_S if exc.kind == "wait" else RETRY_S[min(tries, len(RETRY_S)) - 1]
            fields.update(status="queued", next_try=time.time() + wait)
        log.warning("post %d (%s) failed, now %s: %s", post["id"], post["platform"], fields["status"], exc)
        self._set(post["id"], **fields)
        if exc.kind == "login":         # the others would fail the same way: hold them, and say it once
            self.db.write(("UPDATE posts SET status = 'needs_login', updated_at = ? WHERE platform = ? "
                           "AND status = 'queued'", (time.time(), post["platform"])))

    # Telling the owner

    def news(self) -> list[tuple[int, str]]:
        """What the owner has not been told yet, as (post id, message)."""
        rows = self.db.query("SELECT p.*, c.title, c.file_path, c.approval_status FROM posts p "
                             "JOIN clips c ON c.id = p.clip_id WHERE p.told = 0 ORDER BY p.updated_at LIMIT 20")
        return [(r["id"], self._message(r)) for r in rows]

    def told(self, post_id: int, status: str) -> None:
        self.db.write(("UPDATE posts SET told = 1 WHERE id = ? AND status = ?", (post_id, status)))

    def _message(self, r: dict) -> str:
        name, what = NAMES[r["platform"]], f"clip {r['clip_id']} ({(r['title'] or '')[:80]})"
        if r["status"] == "posted":
            text = f"{'Auto-posted' if r['auto'] else 'Posted'} {what} to {name}" \
                   f"{' as ' + r['privacy'] if r['privacy'] else ''}: {r['url']}"
            if r["approval_status"] == "rejected":
                return text + f"\n**You rejected this clip while it was uploading.** Remove it: {self.manage_link(r)}"
            if r["auto"] and r["privacy"] == "private":
                return text + f"\nAuto-posts stay private for now. To publish this one: {self.manage_link(r)}"
            if r["platform"] == "youtube" and not self.cfg.settings.publish.youtube_audited:
                text += ("\nGoogle keeps uploads private until it audits your project. "
                         f"Check or change that in Studio: {youtube.studio_link(r['url'])}")
            return text
        why, _, step = (r["error"] or "unknown error").partition("\n")
        if r["status"] == "needs_login":
            return f"{name} is on hold for {what}: {why}.\nNext step: {step}"
        if r["status"] == "failed":
            return (f"Could not post {what} to {name}: {why}.\nNext step: {step or 'post it by hand.'} "
                    f"To try again: `!posts retry {r['id']}`. The file is at `{r['file_path']}`.")
        if r["status"] == "queued":
            when = time.strftime("%H:%M", time.localtime(r["next_try"] or time.time()))
            return (f"{name} did not take {what} (try {r['tries']}): {why}.\nNext step: "
                    f"{step or 'nothing, it tries again by itself'} (about {when}).")
        return f"{name}, {what}: {why}."

    @staticmethod
    def manage_link(post: dict) -> str:
        return youtube.studio_link(post["url"]) if post["platform"] == "youtube" else post["url"]

    # Looking at it

    def rows(self) -> list[dict]:
        """Open posts first, then the latest finished ones."""
        out = []
        for r in self.db.query(
                "SELECT p.*, c.title FROM posts p JOIN clips c ON c.id = p.clip_id "
                f"WHERE p.status IN {WAITING} OR p.status IN ('posted', 'failed') "
                f"ORDER BY p.status IN {WAITING} DESC, COALESCE(p.updated_at, p.created_at) DESC LIMIT 15"):
            note = {"uploading": "uploading now", "needs_login": "needs you to log in again"}.get(r["status"])
            if r["status"] == "queued":
                at = r["next_try"] or 0
                at = max(at, self.ready_at(r["platform"]))
                note = "waiting, posting is paused" if self.paused else \
                       "waiting, its daily limit is 0" if at == float("inf") else \
                       "next up" if at <= time.time() else f"waits until {time.strftime('%a %H:%M', time.localtime(at))} at least"
            elif r["status"] == "posted":
                note = f"posted{' as ' + r['privacy'] if r['privacy'] else ''}"
            elif r["status"] == "failed":
                note = f"failed: {(r['error'] or '').partition(chr(10))[0]}"
            out.append({"id": r["id"], "clip_id": r["clip_id"], "title": r["title"], "platform": NAMES[r["platform"]],
                        "status": r["status"], "auto": bool(r["auto"]), "note": note, "url": r["url"]})
        return out

    def summary(self) -> str:
        """One or two plain sentences on the mode and the safety lock."""
        p, rec = self.cfg.settings.publish, self.record()
        mode = "Ask me: nothing posts until you approve it."
        if self.auto:
            mode = f"Auto-post: clips scoring {p.auto_min_score:.0f} or more post without you, "
            mode += ("publicly." if rec["public"] else "privately, on YouTube only.")
        score = (f"You approved {rec['approved']} of the last {rec['of']} clips at that score or above"
                 if rec["of"] else "You have not judged any clips at the auto-post score yet")
        goal = f"public auto-posts stop below {p.auto_floor:.0%}" if rec["public"] else \
               f"public auto-posts need {rec['needed']} of {rec['window']}"
        off = [NAMES[k] for k in UPLOADERS if not self._on(k)]
        return (f"{'POSTING IS PAUSED. ' if self.paused else ''}{mode} {score}; {goal}."
                + (f" Not connected: {', '.join(off)}." if off else ""))

    def keep_files(self) -> set[str]:
        """Clip folders the disk cleanup must leave alone."""
        return {str(Path(r["file_path"]).parent) for r in self.db.query(
            "SELECT DISTINCT c.file_path FROM posts p JOIN clips c ON c.id = p.clip_id "
            f"WHERE p.status IN {WAITING} OR p.status = 'bundle_pending'")}
