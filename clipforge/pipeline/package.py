"""Writes what goes around a clip that passed: hook, title, caption, hashtags.

One text-only AI call, checked in code. A reply that breaks a rule gets one
rewrite with the complaints; whatever still fails falls back to what the editor
wrote. A failure here never costs the clip.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from ..config import SHORT_NAMES, SHORT_TAGS, Config
from ..db import Database
from ..util.log import get_logger
from . import rank as ai

log = get_logger("package")
BANNED = ("wait for it", "watch till the end", "watch until the end", "you won't believe", "watch what happens",
          "this is insane", "thoughts?", "what do you think")
# Says nothing about the clip, or is added for each platform by publish.py.
GENERAL = {"#fyp", "#foryou", "#foryoupage", "#viral", "#trending", "#shorts", "#reels", "#explore", "#explorepage",
           "#justchatting", "#irl", "#twitch", "#twitchclips", "#streamer", "#streamers", "#gaming", "#clips",
           "#kick", "#youtube", "#tiktok", "#reaction"}
# Games the AI likes to guess from the look of the footage: only when someone names them.
GUESSED = {"#fallguys": "fall guys", "#roblox": "roblox", "#fortnite": "fortnite", "#minecraft": "minecraft",
           "#gta6": "gta", "#gta5": "gta", "#gtarp": "gta", "#valorant": "valorant", "#cs2": "counter"}
NOT_A_TOPIC = {"just chatting", "irl", "special events", "talk shows & podcasts", ""}
# Left alone, the AI ends every caption with the same question.
STYLES = ("ask one short question people will argue about", "state a bold opinion about it, no question",
          "build tension and stop right before the payoff, no question",
          "tell them who to send it to, or who will relate, no question",
          "a dry one-line joke about it, no question")
# A hook that ends on one of these was cut off in the middle.
DANGLING = {"a", "an", "the", "to", "of", "for", "and", "or", "but", "in", "on", "at", "with", "his", "her", "their",
            "is", "are", "was", "toward", "towards", "from", "way", "that", "than", "as", "by", "into"}


def tag(text: str) -> str:
    """"Kai Cenat" -> "#kaicenat". Empty when nothing usable is left."""
    name = re.sub(r"[^\w]|_", "", str(text).lower())
    found = SHORT_TAGS.get(f"#{name}", f"#{name}")
    return found if 3 <= len(found) <= 31 and not found[1:].isdigit() else ""


def topic_tags(streamer: str, category: str, topics: list) -> list[str]:
    """The streamer first, then the game, then what the clip is about."""
    game = "" if (category or "").lower() in NOT_A_TOPIC else tag(SHORT_NAMES.get(category.lower(), category))
    tags = [tag(streamer), game] + [t for t in map(tag, topics) if t not in GENERAL]
    return [t for t in dict.fromkeys(tags) if t][:7]


def problems(made: dict, streamer: str, source: str) -> dict[str, str]:
    """What is wrong with each part, by its name. `source` is everything the AI was told."""
    out: dict[str, str] = {}
    known = source.lower()
    words = set(re.findall(r"\w+", known))
    hook, title, caption = made["hook"], made["title"], made["caption"]
    if not 2 <= len(hook.split()) <= 7:
        out["hook"] = "needs 3 to 7 words"
    elif hook.lower().rstrip(".!?…").split()[-1] in DANGLING:
        out["hook"] = "stops in the middle of a sentence"
    if not 10 <= len(title) <= 70:
        out["title"] = "must be 10 to 70 characters"
    if not 40 <= len(caption) <= 220:
        out["caption"] = "must be 60 to 180 characters"
    elif "#" in caption:
        out["caption"] = "must not contain hashtags"
    elif caption.lower().strip(" .!?") == title.lower().strip(" .!?"):
        out["caption"] = "repeats the title"
    for part, text in (("hook", hook), ("title", title), ("caption", caption)):
        if bad := next((b for b in BANNED if b in text.lower()), None):
            out[part] = f'uses the banned phrase "{bad}"'
        # A number nobody said is made up.
        if made_up := [n for n in re.findall(r"\d[\d,.]*\d|\d", text) if n.replace(",", "") not in known.replace(",", "")]:
            out[part] = f"has a number that is not in the clip: {made_up[0]}"
        if big := next((w for w in re.findall(r"\b(hundred|thousand|million|billion)", text.lower()) if w not in known), None):
            out[part] = f'says "{big}", which is not in the clip'
    # A name in the middle of a caption sentence must come from the clip.
    for name in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{2,}", caption):
        if name.lower() not in words and name.lower() not in streamer.lower():
            out.setdefault("caption", f"names {name}, who is not in the clip")
    if len(topic_tags("", "", made["topics"])) < 3:
        out["topics"] = "needs at least 3 specific hashtags"
    return out


def _clean(raw: dict) -> dict:
    def text(key: str) -> str:
        return " ".join(str(raw.get(key) or "").split())
    topics = raw.get("topics")
    return {"hook": text("hook"), "title": text("title"), "caption": text("caption"),
            "topics": [t for t in topics if isinstance(t, str)] if isinstance(topics, list) else []}


async def write(cfg: Config, db: Database | None, *, streamer: str, category: str, stream_title: str, kind: str,
                what_happens: str, said: str, before: str, fallback: dict, cache_dir: Path | None = None) -> dict:
    """{"hook", "title", "caption", "hashtags"}. `fallback` holds the editor's
    own hook, title and hashtags. Never raises."""
    old_hook = fallback.get("hook") or ""
    if len(old_hook.split()) >= 7 and old_hook.lower().split()[-1] in DANGLING:
        old_hook = ""                           # no hook looks better than half of one
    best = {"hook": old_hook, "title": fallback.get("title") or f"{streamer} clip", "caption": "",
            "topics": fallback.get("hashtags") or []}
    if cfg.env.get("DEEPSEEK_API_KEY"):
        style = STYLES[sum(what_happens.encode()) % len(STYLES)]      # the same clip always gets the same one
        told = (f"Caption style: {style}\nStreamer: {streamer}\nCategory: {category}\nStream title: {stream_title}\nKind of moment: {kind}\n"
                f"What happens: {what_happens}\nSaid in the clip: {said[:2500] or '(nothing)'}\n"
                f"Said just before (background only): {before[-800:] or '(unknown)'}")
        messages = [{"role": "system", "content": ai._template("package_system.txt")}, {"role": "user", "content": told}]
        ctx = SimpleNamespace(cache_dir=cache_dir, usage={"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})
        try:
            for turn in range(2):
                reply = await ai._complete(ctx, cfg, db, dict(
                    model=await ai.resolve_model(cfg), temperature=0.7, max_tokens=500, messages=messages,
                    response_format={"type": "json_object"}, extra_body={"thinking": {"type": "disabled"}}), 30.0)
                made = _clean(ai._json_object(reply))
                made["topics"] = [t for t in made["topics"] if GUESSED.get(tag(t), "") in told.lower().replace("grand theft auto", "gta")]
                wrong = problems(made, streamer, told)
                best.update({k: v for k, v in made.items() if k not in wrong})
                if not wrong:
                    break
                log.info("packaging try %d: %s", turn + 1, "; ".join(f"{k} {v}" for k, v in wrong.items()))
                messages = messages + [{"role": "assistant", "content": reply}, {"role": "user", "content":
                    "Fix this and return the whole json again:\n" + "\n".join(f"- {k} {v}" for k, v in wrong.items())}]
        except Exception as exc:
            log.warning("no packaging from the AI, using the editor's: %s", exc)
    return {"hook": best["hook"], "title": best["title"], "caption": best["caption"],
            "hashtags": topic_tags(streamer, category, best["topics"])}
