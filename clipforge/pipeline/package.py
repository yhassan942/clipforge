"""Writes what goes around a clip that passed: hook, title, caption, hashtags.

One text-only AI call, checked in code. A reply that breaks a rule gets one
rewrite with the complaints; whatever still fails falls back to what the editor
wrote, and is flagged so the owner sees it in Discord and it cannot post by
itself. A failure here never costs the clip.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

from ..config import SHORT_NAMES, SHORT_TAGS, Config
from ..db import Database
from ..util.log import get_logger
from . import rank as ai
from .names import known_names, sound

log = get_logger("pipeline.package")
BANNED = ("wait for it", "watch till the end", "watch until the end", "you won't believe", "watch what happens",
          "this is insane", "thoughts?", "what do you think")
# Says nothing about the clip, or is added for each platform by publish.py.
GENERAL = {"#fyp", "#foryou", "#foryoupage", "#viral", "#trending", "#shorts", "#reels", "#explore", "#explorepage",
           "#justchatting", "#irl", "#twitch", "#twitchclips", "#streamer", "#streamers", "#gaming", "#clips",
           "#kick", "#youtube", "#tiktok", "#reaction"}
# Games the AI likes to guess from the look of the footage: only when someone names them.
GUESSED = {"#fallguys": "fall guys", "#roblox": "roblox", "#fortnite": "fortnite", "#minecraft": "minecraft",
           "#gta6": "gta", "#gta5": "gta", "#gtarp": "gta", "#valorant": "valorant", "#cs2": "counter"}
FLAG = "words: "            # starts every note about the words on a clip; editing them in Discord clears it
TITLE_SEARCH, TIKTOK_SEARCH = 40, 100       # characters in which the search words must appear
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


def search_words(streamer: str, category: str = "") -> list[str]:
    """What people type to find this clip: the streamer (or a part of the name:
    "Kai", "Hasan") and the game."""
    parts = re.findall(r"[A-Z]?[a-z]{2,}|[A-Z]{3,}", streamer)
    parts = [p for p in parts if len(p) >= (3 if " " in streamer else 5)]
    game = "" if category.lower() in NOT_A_TOPIC else SHORT_NAMES.get(category.lower(), category)
    return [w.lower() for w in dict.fromkeys([streamer, *parts, game]) if w]


def problems(made: dict, streamer: str, source: str, category: str = "", names: list[str] | None = None) -> dict[str, str]:
    """What is wrong with each part, by its name. `source` is everything the AI
    was told, `names` those from the config that only belong here when it was told them."""
    out: dict[str, str] = {}
    known = source.lower()
    joined = re.sub(r"\W", "", known)            # "Roller Coaster" was said as "rollercoaster"
    words = set(re.findall(r"\w+", f"{known} {SHORT_NAMES.get(category.lower(), '')}".lower()))
    hook, title = made["hook"], made["title"]
    captions = {"caption": made["caption"], "tiktok": made["tiktok"]}
    if not 2 <= len(hook.split()) <= 7:
        out["hook"] = "needs 3 to 7 words"
    elif hook.lower().rstrip(".!?…").split()[-1] in DANGLING:
        out["hook"] = "stops in the middle of a sentence"
    if not 10 <= len(title) <= 70:
        out["title"] = "must be 10 to 70 characters"
    elif streamer and not any(w in title[:TITLE_SEARCH].lower() for w in search_words(streamer)):
        out["title"] = f"must have the streamer's name in the first {TITLE_SEARCH} characters"
    for part, caption in captions.items():
        if not 40 <= len(caption) <= 220:
            out[part] = "must be 60 to 180 characters"
        elif "#" in caption:
            out[part] = "must not contain hashtags"
        elif caption.lower().strip(" .!?") == title.lower().strip(" .!?"):
            out[part] = "repeats the title"
    if "tiktok" not in out:
        if captions["tiktok"].lower().strip(" .!?") == captions["caption"].lower().strip(" .!?"):
            out["tiktok"] = "repeats the Instagram caption"
        elif streamer and not any(w in captions["tiktok"][:TIKTOK_SEARCH].lower() for w in search_words(streamer, category)):
            out["tiktok"] = f"must name the streamer or the game in the first {TIKTOK_SEARCH} characters"
    for part, text in (("hook", hook), ("title", title), *captions.items()):
        if bad := next((b for b in BANNED if b in text.lower()), None):
            out[part] = f'uses the banned phrase "{bad}"'
        # A number nobody said is made up.
        if made_up := [n for n in re.findall(r"\d[\d,.]*\d|\d", text) if n.replace(",", "") not in known.replace(",", "")]:
            out[part] = f"has a number that is not in the clip: {made_up[0]}"
        if big := next((w for w in re.findall(r"\b(hundred|thousand|million|billion)", text.lower()) if w not in known), None):
            out[part] = f'says "{big}", which is not in the clip'
        # A name has to come from the clip. In a caption or hook, a capital in the
        # middle of a sentence shows one; titles capitalize every word, so there
        # it is the names the AI says it used, and the ones from the config.
        used = [n for n in [*made.get("names", []), *(names or [])] if re.search(rf"\b{re.escape(n.lower())}\b", text.lower())]
        if part != "title":
            used += re.findall(r"(?<=[a-z,] )[A-Z][a-z]{2,}", text)
        for name in used:
            if len(whole := re.sub(r"\W", "", name.lower())) >= 6 and whole in joined:
                continue
            if name.lower() not in streamer.lower() and any(w not in words for w in re.findall(r"\w+", name.lower())):
                out.setdefault(part, f"names {name}, who is not in the clip")
    if len(topic_tags("", "", made["topics"])) < 3:
        out["topics"] = "needs at least 3 specific hashtags"
    return out


def spell(text: str, names: list[str]) -> str:
    """Names as their owner writes them, or all lowercase in a casual caption: never "plaqueBoyMax"."""
    for name in names:
        text = re.sub(rf"\b{re.escape(name)}\b", lambda m: m[0] if m[0].islower() else name, text, flags=re.I)
    return text


def full_names(text: str) -> list[tuple[str, str]]:
    """First and last names written out in `text`."""
    return re.findall(r"(?<![.!?] )(?<!^)\b([A-Z][a-z]{2,}) ([A-Z][a-z]{2,})\b", text)


def respell(text: str, people: list[tuple[str, str]]) -> str:
    """"hachim jeffries" -> "hakeem jeffries": the speech can be misheard, so a
    full name with one part right and the other nearly right gets the known spelling."""
    def heard(name: str) -> str:
        """Roughly how a name sounds."""
        return re.sub(r"ee|ea|e", "i", sound(name.lower().replace("ch", "k")))

    def close(a: str, b: str) -> bool:      # by sound: "brownie points" is not "breaking points"
        return a.lower() != b.lower() and a[0].lower() == b[0].lower() and SequenceMatcher(None, heard(a), heard(b)).ratio() >= 0.8

    def as_written(new: str, old: str) -> str:
        """Keep a hashtag in lower case."""
        return new.lower() if old.islower() else new
    for first, last in people:
        text = re.sub(rf"\b(\w{{3,}}) ({last})\b", lambda m: f"{as_written(first, m[1])} {m[2]}" if close(m[1], first) else m[0], text, flags=re.I)
        text = re.sub(rf"\b({first}) (\w{{3,}})\b", lambda m: f"{m[1]} {as_written(last, m[2])}" if close(m[2], last) else m[0], text, flags=re.I)
    return text


def respell_tag(topic: str, source: str) -> str:
    """"#rollercostertycoon" -> "#rollercoastertycoon" when the clip's own words say so."""
    name, words = tag(topic)[1:], re.findall(r"[a-z0-9]+", source.lower())
    if len(name) < 8:
        return topic
    runs = {"".join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)}
    # A plural or a longer form is a different tag, not a mistake.
    near = {r for r in runs if len(r) >= 8 and r[0] == name[0] and r[-1] == name[-1] and SequenceMatcher(None, name, r).ratio() >= 0.93}
    return topic if name in runs or len(near) != 1 else f"#{near.pop()}"


HE_SHE = {"he": {"he", "him", "his", "himself"}, "she": {"she", "her", "hers", "herself"}}


def guessed_gender(text: str, said: str) -> str:
    """"he" or "she" when `text` uses it and nobody in the clip does."""
    used, spoken = (set(re.findall(r"[a-z]+", t.lower())) for t in (text, said))
    return next((g for g, forms in HE_SHE.items() if used & forms and not spoken & forms), "")


def _clean(raw: dict) -> dict:
    """The AI's answer with every field present and of the right type."""
    def text(key: str) -> str:
        return " ".join(str(raw.get(key) or "").split())
    topics = raw.get("topics")
    return {"hook": text("hook"), "title": text("title"), "caption": text("caption"),
            "tiktok": text("tiktok"),
            "names": [n.strip() for n in raw.get("names") if isinstance(n, str) and n.strip()] if isinstance(raw.get("names"), list) else [],
            "topics": [t for t in topics if isinstance(t, str)] if isinstance(topics, list) else []}


async def write(cfg: Config, db: Database | None, *, streamer: str, category: str, stream_title: str, kind: str,
                what_happens: str, said: str, before: str, fallback: dict, cache_dir: Path | None = None) -> dict:
    """{"hook", "title", "caption", "tiktok", "hashtags", "flags"}. `fallback` holds
    the editor's own hook, title and hashtags. `flags` says what still fails. Never raises."""
    old_hook = fallback.get("hook") or ""
    if len(old_hook.split()) >= 7 and old_hook.lower().split()[-1] in DANGLING:
        old_hook = ""                           # no hook looks better than half of one
    best = {"hook": old_hook, "title": fallback.get("title") or f"{streamer} clip", "caption": "",
            "tiktok": "", "topics": fallback.get("hashtags") or []}
    flags = [FLAG + "not checked, the AI gave no answer"]
    names = known_names(cfg, streamer=streamer, stream_title=stream_title, category=category)
    if cfg.env.get("DEEPSEEK_API_KEY"):
        style = STYLES[sum(what_happens.encode()) % len(STYLES)]      # the same clip always gets the same one
        told = (f"Caption style: {style}\nStreamer: {streamer}\nCategory: {category}\nStream title: {stream_title}\nKind of moment: {kind}\n"
                f"What happens: {what_happens}\nSaid in the clip: {said[:2500] or '(nothing)'}\n"
                f"Said just before (background only): {before[-800:] or '(unknown)'}")
        messages = [{"role": "system", "content": ai._template("package_system.txt")}, {"role": "user", "content": told}]
        ctx = SimpleNamespace(cache_dir=cache_dir, usage={"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})
        try:
            good: set[str] = set()              # parts that passed in either try
            for turn in range(2):
                reply = await ai._complete(ctx, cfg, db, dict(
                    model=await ai.resolve_model(cfg), temperature=0.7, max_tokens=700, messages=messages,
                    response_format={"type": "json_object"}, extra_body={"thinking": {"type": "disabled"}}), 30.0)
                made = _clean(ai._json_object(reply))
                made["topics"] = [respell_tag(t, f"{what_happens} {said}") for t in made["topics"]]
                made.update({k: respell(spell(made[k], [streamer, *names]), full_names(f"{what_happens} {stream_title}")) for k in ("hook", "title", "caption", "tiktok")})
                made["topics"] = [t for t in made["topics"] if GUESSED.get(tag(t), "") in told.lower().replace("grand theft auto", "gta")]
                wrong = problems(made, streamer, told, category, names)
                for part in ("hook", "title", "caption", "tiktok"):
                    if guess := guessed_gender(made[part], f"{said} {before[-800:]}"):
                        wrong.setdefault(part, f'says "{guess}", which nobody in the clip does: use the name or "they"')
                best.update({k: v for k, v in made.items() if k not in wrong and k in best})
                failing = {k: v for k, v in wrong.items() if k not in good}
                good |= set(made) - set(wrong)
                flags = [f"{FLAG}{'tiktok caption' if k == 'tiktok' else k} {v}" for k, v in failing.items() if k not in good]
                if not wrong:
                    break
                log.info("packaging try %d: %s", turn + 1, "; ".join(f"{k} {v}" for k, v in wrong.items()))
                messages = messages + [{"role": "assistant", "content": reply}, {"role": "user", "content":
                    "Fix this and return the whole json again:\n" + "\n".join(f"- {k} {v}" for k, v in wrong.items())}]
        except Exception as exc:
            log.warning("no packaging from the AI, using the editor's: %s", exc)
    return {"hook": best["hook"], "title": best["title"], "caption": best["caption"],
            "tiktok": best["tiktok"], "hashtags": topic_tags(streamer, category, best["topics"]), "flags": flags}
