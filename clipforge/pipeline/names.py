"""Makes streamer, game and guest names come out right in what was heard.

A name is only ever taken from the config, the stream title or the category, so
none can be made up. A word is changed when it sounds like exactly one of them
and was written like a name; anything less sure stays as it was heard.
"""
from __future__ import annotations

import re
from dataclasses import replace
from difflib import SequenceMatcher

from ..config import SHORT_NAMES, Config
from .transcribe import Word

NOT_A_GAME = {"", "just chatting", "irl", "special events", "talk shows & podcasts"}
MIN_LETTERS = 4             # shorter names look like too many other words
ALIKE = 0.75
SPOKEN_GAP_S = 0.35         # the parts of one name are said without a pause
# Words that introduce a guest in a stream title.
_GUEST = re.compile(r"(?:@|\bw/\s*@?|\b(?:with|ft|feat|featuring)\b\.?\s+@?)([A-Za-z]\w{2,24})", re.I)
_NOT_GUESTS = {"chat", "the", "you", "viewers", "friends", "my", "subs", "mods", "everyone", "some", "all", "his", "her",
               "boys", "guys", "new", "this", "that", "your", "our", "facecam", "commentary", "gang", "crew"}


def known_names(cfg: Config, *, streamer: str = "", stream_title: str = "", category: str = "") -> list[str]:
    """Every name this stream may mention, the streamer's first."""
    game = "" if category.lower() in NOT_A_GAME else category
    guests = [g for g in _GUEST.findall(stream_title or "") if g.lower() not in _NOT_GUESTS]
    found = [streamer, game, SHORT_NAMES.get(game.lower(), ""), *guests,
             *(s.name for s in cfg.watchlist), *cfg.glossary.values()]
    return list({n.lower(): n for n in reversed(found) if n and n.strip()}.values())[::-1]


def _letters(text: str) -> str:
    """Only the letters and digits."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def sound(text: str) -> str:
    """A rough spelling of how a word sounds: "Lacey" and "Lacy" give the same."""
    s = _letters(text)
    for pattern, to in ((r"ph", "f"), (r"ck", "k"), (r"c(?=[eiy])", "s"), (r"c(?!h)", "k"), (r"q", "k"),
                        (r"(ey|ie|ee|y|i)$", "i"), (r"y", "i"), (r"(?<=[aeo])h", ""), (r"(.)\1+", r"\1")):
        s = re.sub(pattern, to, s)
    return s


def _same_sound(heard: str, name: str) -> bool:
    """Same consonants and vowels, same ending, and nearly the same spelling of the sound."""
    a, b = sound(heard), sound(name)
    bare = [re.sub(r"[aeiou]", "", s) for s in (a, b)]
    vowel_end = [s[-1:] if s[-1:] in "aeiou" else "" for s in (a, b)]
    # "e" and "i" are easily confused ("Sinat", "Cenat"); "Lucy" is not "Lacy".
    vowels = [re.sub(r"[^aiou]", "", s.replace("e", "i")) for s in (a, b)]
    return bool(a and b) and vowels[0] == vowels[1] and bare[0] == bare[1] and len(bare[0]) >= 2 and vowel_end[0] == vowel_end[1] \
        and a[0] == b[0] and SequenceMatcher(None, a, b).ratio() >= ALIKE


def _split(text: str) -> tuple[str, str]:
    """("Lacey", "'s,") from "Lacey's,"."""
    m = re.match(r"^(.*?)((?:['’]s)?[^\w]*)$", text)
    return (m[1], m[2]) if m else (text, "")


def fix_names(words: list[Word], names: list[str]) -> list[Word]:
    """`words` with misheard names corrected. A name heard as several words
    becomes one word over the same time. Fixed words count as clearly heard."""
    # Also the parts of a longer name: "Cenat" alone.
    targets = {n: n for n in names if len(_letters(n)) >= MIN_LETTERS}
    for n in names:
        parts = n.split()
        if len(parts) > 1:
            targets.update({p: p for p in parts if len(_letters(p)) >= 5 and p.isalpha() and n not in SHORT_NAMES.values()
                            and n.lower() not in SHORT_NAMES})
    exact = {_letters(n) for n in names} | {_letters(p) for n in names for p in n.split()}
    out: list[Word] = []
    i = 0
    while i < len(words):
        for size in (3, 2, 1):
            part = words[i:i + size]
            if len(part) < size or any(b.start - a.end > SPOKEN_GAP_S or re.search(r"[^\w]$", a.w)
                                       for a, b in zip(part, part[1:])):
                continue
            core, tail = _split(part[-1].w)
            heard = " ".join([w.w for w in part[:-1]] + [core])
            joined = _letters(heard)
            if not joined:
                continue
            if size == 1:
                if joined in exact or not core[:1].isupper():
                    continue        # right already, or written like an ordinary word
                first = not out or out[-1].w.rstrip().endswith((".", "?", "!"))
                # Every sentence starts with a capital, so there it has to sound exactly the same.
                hits = {t for t in targets if " " not in t and (sound(core) == sound(t) if first else _same_sound(core, t))}
            else:
                same = {t for t in targets if _letters(t) == joined}
                near = {t for t in targets if " " in t and len(t.split()) == len(heard.split()) == size and any(w.w[:1].isupper() for w in part)
                        and all(_letters(a) == _letters(b) or _same_sound(a, b) for a, b in zip(heard.split(), t.split()))}
                hits = same or near
                if any(heard.lower() == t.lower() for t in hits):
                    continue        # heard right: leave it as separate words
            if len({h.lower() for h in hits}) == 1:
                out.append(replace(part[0], w=hits.pop() + tail, end=part[-1].end, prob=1.0))
                i += size
                break
        else:
            out.append(words[i])
            i += 1
    return out
