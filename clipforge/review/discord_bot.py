"""The Discord bot: every finished clip is posted to a private channel with
Approve / Trim / Layout / Reject buttons, so the owner can decide from a phone.

In "Ask me" mode nothing is published without a tap here. In auto-post mode a
high-scoring clip posts by itself and arrives with only Approve and Reject, so
the owner's answer still counts. The buttons work after a restart: Discord
sends back each button's fixed id, and on_ready registers the open clips again.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING

import discord

from ..config import Config
from ..db import Database
from ..pipeline.package import FLAG, tag
from ..pipeline.process import rerender
from ..pipeline.taste import EDIT_REASONS
from ..posting.queue import NAMES
from ..posting.youtube import studio_link
from ..render.render import LAYOUTS
from ..util.log import get_logger

if TYPE_CHECKING:
    from ..supervisor import Supervisor

# Not named "discord": that name belongs to the discord.py library, whose logs are muted.
log = get_logger("review.discord_bot")


def clip_embed(clip: dict) -> discord.Embed:
    """The card that describes a clip: score, length, evidence and warnings."""
    age = int(time.time() - (clip.get("moment_ts") or time.time()))
    flags = clip.get("quality_flags") or []
    embed = discord.Embed(title=clip["title"][:250],
                          color=0xE6B800 if flags else 0x2ECC71)
    embed.add_field(name="Streamer", value=f"{clip['streamer']} ({clip['platform']})")
    embed.add_field(name="Score", value=f"{clip['score']:.0f} · {clip.get('clip_type') or 'other'}")
    pieces = clip.get("edit") or []
    length = sum(p["src_b"] - p["src_a"] for p in pieces) if pieces else clip["end_s"] - clip["start_s"]
    edits = []
    if any(p.get("source") == "cold" for p in pieces):
        edits.append("cold open")
    main = [p for p in pieces if p.get("source") == "main"]
    cuts = sum(1 for a, b in zip(main, main[1:]) if b["src_a"] > a["src_b"] + 0.01)
    if cuts > 0:
        edits.append(f"{cuts} jump cut{'s' if cuts > 1 else ''}")
    embed.add_field(name="Moment", value=f"{age // 60}m {age % 60}s ago · {length:.0f}s · {clip['layout']}"
                    + (f" · {', '.join(edits)}" if edits else ""))
    if clip.get("what_happens"):
        embed.add_field(name="What happens", value=clip["what_happens"][:1000], inline=False)
    if clip.get("signals"):
        embed.add_field(name="Why it was picked", value="\n".join(clip["signals"])[:1000], inline=False)
    embed.add_field(name="Hook", value=clip.get("hook_text") or "-", inline=False)
    if clip.get("caption"):
        embed.add_field(name="Instagram caption" if clip.get("tiktok_caption") else "Caption", value=clip["caption"][:1000], inline=False)
    if clip.get("tiktok_caption"):
        embed.add_field(name="TikTok caption", value=clip["tiktok_caption"][:1000], inline=False)
    embed.add_field(name="Hashtags (plus #fyp and the like when posted)", value=" ".join(clip.get("hashtags") or []) or "-", inline=False)
    if wording := [f.removeprefix(FLAG) for f in flags if f.startswith(FLAG)]:
        embed.add_field(name="⚠️ Check the words", value="\n".join(wording)[:1000], inline=False)
    if others := [f for f in flags if not f.startswith(FLAG)]:
        embed.add_field(name="Quality notes", value=", ".join(others), inline=False)
    embed.set_footer(text=f"clip {clip['id']} · {clip.get('reason') or ''}"[:2000])
    return embed


class ClipView(discord.ui.View):
    """The buttons under one clip. Only the owner's presses count."""

    def __init__(self, bot: "ApprovalBot", clip_id: int):
        super().__init__(timeout=None)      # the supervisor expires clips, so a restart does not reset the clock
        self.bot = bot
        self.clip_id = clip_id
        self.message: discord.Message | discord.PartialMessage | None = None
        clip = bot.db.get("clips", clip_id) or {}
        if clip.get("kind") == "longcut" or clip.get("auto_post"):
            # A long cut is built from finished clips, so it cannot be re-trimmed.
            # An auto-posted clip may be uploading, so its file must not change.
            for item in list(self.children):
                if getattr(item, "label", "") not in ("Approve", "Reject"):
                    self.remove_item(item)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Discord asks this before every button: only the owner may press one."""
        if interaction.user.id != self.bot.owner_id:
            await interaction.response.send_message("Only the owner can do that.", ephemeral=True)
            return False
        return True

    async def _finish(self, label: str) -> None:
        """Switch the buttons off and show what was decided."""
        self.bot.views.pop(self.clip_id, None)
        for item in self.children:
            item.disabled = True
        if self.message:
            try:
                await self.message.edit(content=f"**{label}**", view=self)
            except Exception as exc:        # only the look of the message: the decision is already saved
                log.warning("could not update the message of clip %d: %s", self.clip_id, exc)
        self.stop()

    async def _rerender(self, interaction: discord.Interaction, **changes) -> None:
        """Make the clip again with a change, and show the new one."""
        await interaction.response.defer()
        clip = self.bot.db.get("clips", self.clip_id)
        if clip["approval_status"] != "pending":
            await interaction.followup.send("That clip was already handled.", ephemeral=True)
            return
        try:
            clip = await rerender(clip, self.bot.cfg, self.bot.db, **changes)
        except Exception as exc:
            await interaction.followup.send(f"Re-render failed: {exc}", ephemeral=True)
            return
        if self.message:
            await self.message.edit(embed=clip_embed(clip),
                                    attachments=[discord.File(clip["preview_path"])], view=self)

    @discord.ui.button(label="Approve", custom_id="clip:approve", style=discord.ButtonStyle.success, emoji="✅")
    async def approve(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await interaction.response.defer()
        if not await self.bot.supervisor.approve_clip(self.clip_id, str(interaction.user.id)):
            await interaction.followup.send("That clip was already handled.", ephemeral=True)

    @discord.ui.button(label="Start -3s", custom_id="clip:start-", style=discord.ButtonStyle.secondary)
    async def start_earlier(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await self._rerender(interaction, start_delta=-3)

    @discord.ui.button(label="Start +3s", custom_id="clip:start+", style=discord.ButtonStyle.secondary)
    async def start_later(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await self._rerender(interaction, start_delta=3)

    @discord.ui.button(label="End -3s", custom_id="clip:end-", style=discord.ButtonStyle.secondary)
    async def end_earlier(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await self._rerender(interaction, end_delta=-3)

    @discord.ui.button(label="End +3s", custom_id="clip:end+", style=discord.ButtonStyle.secondary)
    async def end_later(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await self._rerender(interaction, end_delta=3)

    @discord.ui.button(label="Layout", custom_id="clip:layout", style=discord.ButtonStyle.secondary, emoji="🔁", row=1)
    async def layout(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        clip = self.bot.db.get("clips", self.clip_id)
        nxt = LAYOUTS[(LAYOUTS.index(clip["layout"]) + 1) % len(LAYOUTS)]
        await self._rerender(interaction, layout=nxt)

    @discord.ui.button(label="Reject", custom_id="clip:reject", style=discord.ButtonStyle.danger, emoji="❌", row=1)
    async def reject(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        # Ask why in one more tap. The reason is fed back to the AI editor,
        # which is how it learns what this channel does not want.
        await interaction.response.send_message("Why reject it?", view=RejectView(self), ephemeral=True)

    @discord.ui.button(label="Edit words", custom_id="clip:title", style=discord.ButtonStyle.secondary, emoji="✏️", row=1)
    async def edit_title(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await interaction.response.send_modal(TitleModal(self))


REJECT_REASONS = ["boring, nothing happens", "no payoff", "needs context to understand",
                  "cut starts or ends wrong", "duplicate of another clip", "just chat hype (subs, raid)",
                  "bad layout or video", "other"]


class RejectView(discord.ui.View):
    """The list of reasons to pick from after Reject."""

    def __init__(self, clip_view: ClipView):
        super().__init__(timeout=120)
        self.clip_view = clip_view
        select = discord.ui.Select(placeholder="Pick a reason (next you can add your own words)",
                                   options=[discord.SelectOption(label=r) for r in REJECT_REASONS])
        select.callback = self.chosen
        self.select = select
        self.add_item(select)

    async def chosen(self, interaction: discord.Interaction) -> None:
        """Save the rejection, then offer to add words."""
        reason = self.select.values[0]
        done = await self.clip_view.bot.supervisor.reject_clip(self.clip_view.clip_id, reason)
        await interaction.response.edit_message(
            content=f"Rejected: {reason}. Want to say why in your own words? It learns from that." if done
            else "That clip was already handled.",
            view=NoteView(self.clip_view.bot, self.clip_view.clip_id) if done else None)


class NoteView(discord.ui.View):
    """After a rejection: a button to explain it. Optional, the rejection is already saved."""

    def __init__(self, bot: "ApprovalBot", clip_id: int):
        super().__init__(timeout=14 * 60)       # Discord lets a private reply be edited for 15 minutes
        self.bot, self.clip_id = bot, clip_id

    @discord.ui.button(label="Write why", style=discord.ButtonStyle.primary, emoji="✍️")
    async def write(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        """Open the text box."""
        await interaction.response.send_modal(NoteModal(self.bot, self.clip_id))


class NoteModal(discord.ui.Modal, title="Why did you reject it?"):
    """The text box for saying why in your own words."""

    note = discord.ui.TextInput(label="In your own words", style=discord.TextStyle.paragraph, max_length=500,
                                placeholder="For example: the joke only works if you saw the last ten minutes")

    def __init__(self, bot: "ApprovalBot", clip_id: int):
        super().__init__()
        self.bot, self.clip_id = bot, clip_id

    async def on_submit(self, interaction: discord.Interaction) -> None:
        """Save the words and say what they will change."""
        saved = self.bot.supervisor.add_note(self.clip_id, str(self.note.value))
        reason = (self.bot.db.get("clips", self.clip_id) or {}).get("reject_reason")
        text = "Nothing was saved." if not saved else \
            "Saved. It is about how the clip was made, so it does not change which moments get picked." \
            if reason in EDIT_REASONS else "Saved. The next clips are judged with this in mind."
        await interaction.response.edit_message(content=text, view=None)


class TitleModal(discord.ui.Modal, title="Edit the words"):
    """A pop-up form to change the title, on-screen hook, caption and hashtags. Changing the
    hook re-renders the clip, since the hook is burned into the video."""

    def __init__(self, view: ClipView):
        super().__init__()
        self.view = view
        clip = view.bot.db.get("clips", view.clip_id)
        self.new_title = discord.ui.TextInput(label="Title", default=clip["title"][:100], max_length=100)
        self.new_hook = discord.ui.TextInput(label="Hook (max 7 words, blank for none)", required=False,
                                             default=clip.get("hook_text") or "", max_length=60)
        self.add_item(self.new_title)
        self.add_item(self.new_hook)
        self.new_caption = discord.ui.TextInput(label="Caption (Instagram, YouTube)", required=False, max_length=400,
                                                style=discord.TextStyle.paragraph, default=(clip.get("caption") or "")[:400])
        self.new_tags = discord.ui.TextInput(label="Hashtags (#fyp and the like are added)", required=False,
                                             max_length=200, default=" ".join(clip.get("hashtags") or [])[:200])
        self.new_tiktok = discord.ui.TextInput(label="TikTok caption (blank: same as above)", required=False, max_length=400,
                                               style=discord.TextStyle.paragraph, default=(clip.get("tiktok_caption") or "")[:400])
        self.add_item(self.new_caption)
        self.add_item(self.new_tiktok)
        self.add_item(self.new_tags)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        """Save the new texts, and make the clip again when the text on screen changed."""
        clip = self.view.bot.db.get("clips", self.view.clip_id)
        hook = " ".join(str(self.new_hook.value).split()[:7])
        title = str(self.new_title.value).strip() or clip["title"]
        if clip["approval_status"] != "pending":
            await interaction.response.send_message("That clip was already handled.", ephemeral=True)
            return
        tags = [t for t in map(tag, str(self.new_tags.value).split()) if t]
        self.view.bot.db.update("clips", clip["id"], caption=str(self.new_caption.value).strip(),
                                tiktok_caption=str(self.new_tiktok.value).strip(),
                                # The owner has read them now, so the notes about the words are settled.
                                quality_flags_json=[f for f in clip.get("quality_flags") or [] if not f.startswith(FLAG)],
                                hashtags_json=list(dict.fromkeys(tags)))
        if hook != (clip.get("hook_text") or "") and clip.get("kind") != "longcut":
            await self.view._rerender(interaction, hook_text=hook, title=title)
            return
        self.view.bot.db.update("clips", clip["id"], title=title)
        await interaction.response.edit_message(embed=clip_embed(self.view.bot.db.get("clips", clip["id"])))


class ApprovalBot(discord.Client):
    """The bot: sends clips to the private channel and listens for commands."""

    def __init__(self, cfg: Config, db: Database, supervisor: "Supervisor | None" = None):
        intents = discord.Intents.default()
        # Needed to read "!clip" style commands. Turn on "Message Content
        # Intent" for the bot in the Discord developer portal (docs/INSTALL.md, Discord).
        intents.message_content = True
        super().__init__(intents=intents)
        self.cfg = cfg
        self.db = db
        self.supervisor = supervisor
        self.channel_id = int(cfg.env.get("DISCORD_APPROVAL_CHANNEL_ID") or 0)
        self.owner_id = int(cfg.env.get("DISCORD_OWNER_USER_ID") or 0)
        self.ready = asyncio.Event()
        self.views: dict[int, ClipView] = {}
        # Without Discord settings the bot is off and clips are only saved to disk.
        self.enabled = bool(cfg.env.get("DISCORD_BOT_TOKEN") and self.channel_id and self.owner_id)

    async def on_ready(self) -> None:
        """Logged in: make the buttons on older messages work again."""
        log.info("discord bot logged in as %s", self.user)
        self.restore_views()
        self.ready.set()

    def restore_views(self) -> None:
        """Make the buttons of clips sent before a restart work again."""
        for clip in self.db.query("SELECT id FROM clips WHERE approval_status = 'pending' AND discord_message_id IS NOT NULL"):
            if clip["id"] not in self.views:
                view = self._old_view(clip["id"])
                self.add_view(view, message_id=view.message.id)
                self.views[clip["id"]] = view

    def _old_view(self, clip_id: int) -> ClipView:
        """The buttons for a message sent before the restart."""
        view = ClipView(self, clip_id)
        message_id = int(self.db.get("clips", clip_id)["discord_message_id"])
        view.message = self.get_partial_messageable(self.channel_id).get_partial_message(message_id)
        return view

    async def _channel(self):
        """The approval channel."""
        return self.get_channel(self.channel_id) or await self.fetch_channel(self.channel_id)

    async def post_clip(self, clip: dict) -> None:
        """Send a finished clip with its buttons."""
        if not self.enabled:
            log.info("clip saved (Discord off): %s", clip["file_path"])
            return
        await self.ready.wait()
        view = ClipView(self, clip["id"])
        tier1 = clip["score"] >= 85
        content = f"<@{self.owner_id}> new clip" if tier1 else "New clip"
        if clip.get("auto_post"):
            content += (". **It posts by itself.** Approve or Reject still counts, and Reject "
                        "stops it if it is not up yet.")
        channel = await self._channel()
        message = await channel.send(content=content, embed=clip_embed(clip),
                                     file=discord.File(clip["preview_path"]), view=view,
                                     silent=not tier1)
        view.message = message
        self.views[clip["id"]] = view
        self.db.update("clips", clip["id"], discord_message_id=str(message.id))

    async def mark(self, clip_id: int, label: str) -> None:
        """Disable a clip's buttons after it was approved or rejected anywhere."""
        if not self.enabled:
            return
        view = self.views.get(clip_id)
        if not view and (self.db.get("clips", clip_id) or {}).get("discord_message_id") and self.is_ready():
            view = self._old_view(clip_id)
        if view:
            await view._finish(label)

    async def send_bundle(self, clip: dict, bundle: dict, manual: list[dict], queued: list[dict]) -> None:
        """Send the file and caption for the platforms in `manual` to the channel, and
        say where ClipForge posts it itself."""
        if not self.enabled:
            return
        await self.ready.wait()
        names = [NAMES[p["platform"]] for p in manual]
        head = f"**Post this to {', '.join(names[:-1])} and {names[-1]}** (clip {clip['id']})." if len(names) > 1 \
            else f"**Post this to {names[0]}** (clip {clip['id']})." if names else f"Clip {clip['id']}."
        for p in queued:
            name = NAMES[p["platform"]]
            if p["status"] == "unconfirmed":
                head += f"\n{name}: it may already be up. Check the account, then use `!posts confirm` or `!posts repost`."
            elif p["status"] != "posted":
                head += f"\n{name}: in the queue, I will tell you when it is up."
            elif p["privacy"] == "private":
                head += f"\n{name}: already up as private. Make it public: {studio_link(p['url'])}"
            else:
                head += f"\n{name}: {p['url']}"
        head += f"\nFull quality on the PC: `{bundle['video']}`"
        await (await self._channel()).send(content=f"{head}\nCaption:\n```\n{bundle['caption'][:1500]}\n```",
                                             file=discord.File(bundle["phone_video"], filename="clip.mp4"))
        if any(p["platform"] == "instagram" for p in manual) and bundle.get("instagram"):
            await (await self._channel()).send(f"For Instagram:\n```\n{bundle['instagram'][:1800]}\n```")
        if any(p["platform"] == "youtube" for p in manual):
            await (await self._channel()).send(f"For YouTube, the title and then the description:\n```\n{bundle['youtube'][:1800]}\n```")

    async def notify(self, text: str) -> bool:
        """Post a message in the channel. False when it did not get through."""
        if not self.enabled:
            log.info("%s", text)
            return True
        try:
            await self.ready.wait()
            await (await self._channel()).send(text[:1900])
            return True
        except Exception as exc:
            log.warning("discord notify failed: %s", exc)
            return False

    async def on_message(self, message: discord.Message) -> None:
        """"!" commands from the owner. The supervisor answers them."""
        if message.author.id != self.owner_id or not message.content.startswith("!"):
            return
        if self.supervisor is None:
            return
        command, _, arg = message.content[1:].partition(" ")
        reply = await self.supervisor.handle_command(command.lower(), arg.strip())
        if reply:
            await message.channel.send(reply[:1900])


async def run_bot(bot: ApprovalBot) -> None:
    """Log in and stay connected. Returns at once when Discord is not set up."""
    token = bot.cfg.env.get("DISCORD_BOT_TOKEN", "")
    if not bot.enabled:
        log.warning("Discord is not configured; clips will only be saved to disk")
        return
    await bot.start(token)
