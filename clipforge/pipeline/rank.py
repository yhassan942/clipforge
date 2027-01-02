"""Judges a candidate clip with an LLM, in two steps.

Triage is short and cheap: what happens, what kind of moment, keep or drop.
Survivors go to the judge, which sees more frames around the payoff, proves its
claim, cuts the clip and writes the packaging. The final score is computed here
from the separate ratings, with a minimum for each.

DeepSeek speaks the OpenAI wire format, so the regular `openai` SDK is pointed
at DeepSeek's base URL. If the call fails, times out or the daily budget is
spent, NotJudged is raised and the supervisor holds the moment for a retry.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import re
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Callable, NamedTuple

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..config import Config
from ..db import Database
from ..util.log import get_logger
from . import proof

log = get_logger("pipeline.rank")

# USD per million tokens for the flash model, peak rate; used only to estimate spend.
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 1.20


KINDS = ("funny", "rage", "drama", "skill", "other")
CHECKS = ("first_line", "one_idea", "clean_end", "no_outside", "length")


class Triage(BaseModel):
    """The short first answer: is this worth a closer look?"""

    what_happens: str = ""
    kind: str = "other"
    hook: float = 5
    payoff: float = 5
    standalone: float = 5
    keep: bool = True
    payoff_s: float | None = None
    reason: str = ""


class RankResult(BaseModel):
    """The judge's answer. Anything missing or out of range is corrected here."""

    model_config = ConfigDict(populate_by_name=True)
    what_happens: str = ""
    verdict: str = "post"
    start_s: float | None = None
    end_s: float | None = None
    payoff_s: float | None = None
    framing: str | None = ""   # "full": nothing may be cropped off the sides; "center": crop is fine
    score: float = Field(0, ge=0, le=100)          # computed by `score_of`, whatever the model says
    hook: float = 5
    payoff: float = 5
    standalone: float = 5
    category: str = Field("other", validation_alias=AliasChoices("kind", "category"))
    quote: str = ""
    quote_s: float | None = None
    frame_s: float | None = None
    frame_shows: str = ""
    test_passed: bool = True
    test_note: str = ""
    checks: dict[str, float] = {}
    start_adjust_s: float = 0.0
    end_adjust_s: float = 0.0
    title: str = ""
    title_options: list[str] = []
    hook_text: str = ""
    hook_options: list[str] = []
    context_text: str = ""
    hashtags: list[str] = []
    reason: str = ""
    source: str = "llm"

    @field_validator("quote", "frame_shows", "test_note", "reason", "what_happens", mode="before")
    @classmethod
    def text_or_empty(cls, v) -> str:
        return str(v or "")

    @field_validator("start_adjust_s", "end_adjust_s")
    @classmethod
    def clamp_adjust(cls, v: float) -> float:
        return max(-6.0, min(6.0, float(v)))

    @field_validator("hook_text")
    @classmethod
    def short_hook(cls, v: str) -> str:
        return " ".join(v.split()[:7])

    @field_validator("context_text")
    @classmethod
    def short_context(cls, v: str) -> str:
        return " ".join(str(v or "").split()[:10])

    @field_validator("title")
    @classmethod
    def short_title(cls, v: str) -> str:
        return v.strip()[:100]


class Example(NamedTuple):
    """One moment the owner liked or turned down."""
    liked: bool
    kind: str
    text: str
    why: str = ""


def example_lines(examples: list[Example], kind: str = "", each: int = 6) -> list[str]:
    """Up to `each` liked and `each` turned down, the same kind first."""
    out = []
    for liked in (True, False):
        mine = sorted((e for e in examples if e.liked == liked), key=lambda e: bool(kind) and e.kind != kind)
        word = "APPROVED" if liked else "REJECTED"
        out += [f"{word}{f' ({e.why})' if e.why else ''}: {e.text}" for e in mine[:each]]
    return out


@dataclass
class RankContext:
    """Everything the AI gets to see about one moment."""

    streamer: str
    platform: str
    tier: int
    category: str
    stream_title: str
    peak_offset_s: float
    hype_peak: float
    chat_z: float
    audio_z: float
    motion_z: float
    start_s: float
    end_s: float
    quality_flags: list[str]
    words: list  # list[Word]
    chat_sample: list[str]
    snapshot_dur: float = 0.0
    taste: list["Example"] = field(default_factory=list)              # the owner's own choices
    notes: list[str] = field(default_factory=list)                   # rules learned from those choices
    sound: str = ""                                                  # the loudness near the peak, in words
    more_frames: Callable[[float], list[tuple[float, Path]]] | None = None   # frames around a second, for the judge
    force: bool = False                                              # the owner asked for this clip: never dropped early
    frames: list[tuple[float, Path]] = field(default_factory=list)   # (snapshot seconds, jpeg)
    context_lines: list[str] = field(default_factory=list)           # what was said before the footage
    viewer_titles: list[str] = field(default_factory=list)           # titles of clips viewers made
    signals: list[str] = field(default_factory=list)                 # evidence, one line each
    strong: bool = False                                             # viewer consensus or "clip that"
    cache_dir: Path | None = None                                    # tests only: reuse stored replies
    usage: dict = field(default_factory=lambda: {"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})


def _template(name: str) -> str:
    """Read one of the instructions in clipforge/prompts."""
    # The same bytes on every call, so DeepSeek's cache can hit; everything
    # that changes goes in the user message.
    return resources.files("clipforge").joinpath(f"prompts/{name}").read_text(encoding="utf-8")


def system_prompt(category_hints: dict[str, str], category: str) -> str:
    """The judge's instructions."""
    return _template("judge_system.txt")


def transcript_lines(words: list, gap: float = 0.8, longest: int = 12) -> str:
    """One time per line instead of per word: about a quarter of the tokens."""
    lines, current = [], []
    for i, w in enumerate(words):
        current.append(w)
        last = i + 1 == len(words)
        if last or words[i + 1].start - w.end > gap or len(current) >= longest or w.w.rstrip().endswith((".", "?", "!")):
            lines.append(f"[{current[0].start:.1f}] {' '.join(x.w.strip() for x in current)}")
            current = []
    return "\n".join(lines)


def user_prompt(ctx: RankContext, category_hints: dict[str, str], *, triage: Triage | None = None) -> str:
    """What is different for every moment: the stream, the words, the sound and the owner's taste."""
    hint = category_hints.get(ctx.category) or category_hints.get("default", "funny moments")
    parts = []
    taste = example_lines(ctx.taste, triage.kind if triage else "")
    if taste:
        parts.append("The owner's own choices:\n" + "\n".join(taste))
    if ctx.notes:
        parts.append("What the owner's choices have in common, learned from clips they watched:\n" + "\n".join(ctx.notes)
                     + "\nCompare this moment with the approved choice most like it: what does it share, what is missing? "
                       "If an AVOIDS line describes what carries this moment and no WANTS line fits, turn it down and say which.")
    parts.append(f"Streamer: {ctx.streamer} ({ctx.platform})\nCategory: {ctx.category or 'unknown'}\n"
                 f"Stream title: {ctx.stream_title}\nMoment types that do well in this category: {hint}\n"
                 f"The footage runs from 0.0s to {ctx.snapshot_dur:.1f}s. The detector's peak is at {ctx.peak_offset_s:.1f}s.")
    parts.append("Why this moment was flagged:\n" + ("\n".join(f"- {x}" for x in ctx.signals) or "- detector peak only"))
    if ctx.sound:
        parts.append(f"Sound near the peak: {ctx.sound}")
    if ctx.quality_flags:
        parts.append(f"Quality flags: {', '.join(ctx.quality_flags)}")
    if ctx.context_lines:
        parts.append("Said in the 2 minutes BEFORE this footage (context only, it cannot be in the clip):\n"
                     + "\n".join(ctx.context_lines[-15:]))
    if ctx.viewer_titles:
        parts.append("Viewers clipped this themselves. Their titles:\n" + "\n".join(f"- {t}" for t in ctx.viewer_titles[:8]))
    parts.append("Transcript of the footage, [seconds] at the start of each line:\n"
                 + (transcript_lines(ctx.words[:600]) or "(no speech detected)"))
    parts.append("Chat during the footage:\n" + ("\n".join(ctx.chat_sample[:25]) or "(no chat available)"))
    if triage:
        at = f" near {triage.payoff_s:.1f}s" if triage.payoff_s is not None else ""
        parts.append(f"The assistant's note: {triage.kind}{at}. {triage.what_happens} {triage.reason}")
    if ctx.frames:
        parts.append(f"{len(ctx.frames)} still frames from the footage follow, each labeled with its time.")
    parts.append("Return the json object now.")
    return "\n\n".join(parts)


def contact_sheet(frames: list[tuple[float, Path]], width: int = 400) -> tuple[bytes, list[float]]:
    """All readable frames in one picture, three per row, in time order from
    the top left, and the time of each."""
    from PIL import Image

    pictures, times = [], []
    for t, path in frames:
        try:
            with Image.open(io.BytesIO(Path(path).read_bytes())) as im:
                pictures.append(im.convert("RGB").resize((width, round(width * im.height / im.width))))
            times.append(t)
        except OSError as exc:
            log.warning("skipping a frame that cannot be read: %s", exc)
    if not pictures:
        raise NotJudged("no frames could be read from the footage")
    height = max(p.height for p in pictures)
    sheet = Image.new("RGB", (width * min(3, len(pictures)), height * -(-len(pictures) // 3)))
    for i, p in enumerate(pictures):
        sheet.paste(p, (i % 3 * width, i // 3 * height))
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=80)
    return out.getvalue(), times


def user_content(ctx: RankContext, category_hints: dict[str, str], *, with_frames: bool, sheet: bool = False,
                 triage: Triage | None = None) -> str | list[dict]:
    """The user message: plain text, or text followed by labeled frames."""
    text = user_prompt(ctx if with_frames else _without_frames(ctx), category_hints, triage=triage)
    if not with_frames or not ctx.frames:
        return text
    parts: list[dict] = [{"type": "text", "text": text}]
    if sheet:
        picture, shown = contact_sheet(ctx.frames)
        data = base64.b64encode(picture).decode("ascii")
        times = ", ".join(f"{t:.1f}s" for t in shown)
        parts.append({"type": "text", "text": f"All frames in one picture, left to right, top to bottom: {times}"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
        return parts
    for t, path in ctx.frames:
        try:
            data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        except OSError:
            continue
        parts.append({"type": "text", "text": f"Frame at {t:.1f}s:"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    return parts


def _without_frames(ctx: RankContext) -> RankContext:
    """The same moment without pictures, so the text does not mention any."""
    return replace(ctx, frames=[])


def _json_object(text: str) -> dict:
    """The model's reply. Tolerates code fences and stray text around the object."""
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no json object in reply")
    return json.loads(match.group(0))


def parse_rank_json(text: str) -> RankResult:
    """Read the judge's answer."""
    return RankResult(**_json_object(text))


def score_of(hook: float, payoff: float, standalone: float) -> float:
    """0 to 100. The payoff counts most: without it there is no clip."""
    clamp = lambda v: max(0.0, min(10.0, float(v)))
    return round(4.5 * clamp(payoff) + 3.0 * clamp(hook) + 2.5 * clamp(standalone), 1)


def weak_rating(r: "RankResult | Triage", cfg: Config) -> str:
    """The first rating under its minimum, or "". A strong hook cannot rescue a weak payoff."""
    for name, least in (("payoff", cfg.settings.rank.min_payoff), ("hook", cfg.settings.rank.min_hook),
                        ("standalone", cfg.settings.rank.min_standalone)):
        if getattr(r, name) < least:
            return f"{name} {getattr(r, name):g} of 10, needs {least:g}"
    return ""


def failed_check(r: RankResult, ctx: RankContext, cfg: Config) -> str:
    """Why the judge's own answer does not hold up, or ""."""
    if weak := weak_rating(r, cfg):
        return weak
    if r.category in cfg.settings.rank.skip_kinds:
        return f"kind {r.category} is switched off (rank.skip_kinds)"
    if wrong := proof.check(r.quote, r.quote_s, r.frame_s, r.frame_shows, ctx.words, [t for t, _ in ctx.frames]):
        return f"no proof: {wrong}"
    if not r.test_passed:
        return f"fails the {r.category} test: {r.test_note}"
    if r.category in ("funny", "drama"):
        total = sum(max(0.0, min(2.0, float(r.checks.get(k, 0)))) for k in CHECKS)
        if total < cfg.settings.rank.min_stands_alone:
            return f"stands alone {total:g} of 10, needs {cfg.settings.rank.min_stands_alone:g}"
    return ""


class NotJudged(Exception):
    """The AI editor gave no verdict. The moment must wait or expire, never render."""


_client = None
_model_checked: str | None = None
RETRY_DELAY_S = 2.0


def _get_client(cfg: Config):
    """The connection to DeepSeek, made once."""
    global _client
    if _client is None:
        from openai import AsyncOpenAI

        _client = AsyncOpenAI(api_key=cfg.env.get("DEEPSEEK_API_KEY", ""),
                              base_url=cfg.env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                              timeout=cfg.settings.rank.timeout_s, max_retries=1)
    return _client


async def resolve_model(cfg: Config) -> str:
    """Check the configured model exists. DeepSeek renames models often, so if
    it is gone, pick the newest "flash" model from GET /models."""
    global _model_checked
    if _model_checked:
        return _model_checked
    wanted = cfg.settings.rank.model
    try:
        models = [m.id for m in (await _get_client(cfg).models.list()).data]
    except Exception as exc:
        log.warning("could not list DeepSeek models (%s); using %s", exc, wanted)
        _model_checked = wanted
        return wanted
    if wanted in models:
        _model_checked = wanted
    else:
        flash = sorted(m for m in models if "flash" in m)
        _model_checked = (flash[-1] if flash else models[0]) if models else wanted
        log.warning("model %s is not offered; using %s instead (available: %s)", wanted, _model_checked, models)
    return _model_checked


def cache_key(request: dict) -> str:
    """Model, prompt, settings and images together, so any change is a new key."""
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()


async def _complete(ctx: RankContext, cfg: Config, db: Database | None, request: dict, timeout: float) -> str:
    """One API call, or its stored reply when ctx.cache_dir is set. Adds to ctx.usage
    what the call costs, stored or not; only real calls count toward the budget."""
    path = ctx.cache_dir / f"{cache_key(request)}.json" if ctx.cache_dir else None
    if path and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        ctx.usage["cached"] += 1
    else:
        # Checked here too, so the bad-JSON retry cannot run past the cap.
        if db is not None and db.llm_cost_today() >= cfg.settings.rank.daily_cost_cap_usd:
            raise NotJudged("the daily AI budget is spent (rank.daily_cost_cap_usd)")
        reply = await asyncio.wait_for(
            _get_client(cfg).chat.completions.create(**request, timeout=timeout), timeout=timeout + 5)
        saved = {"content": reply.choices[0].message.content or "", "finish": reply.choices[0].finish_reason,
                 "input": reply.usage.prompt_tokens if reply.usage else 0,
                 "output": reply.usage.completion_tokens if reply.usage else 0}
        saved["cost"] = (saved["input"] * PRICE_IN_PER_M + saved["output"] * PRICE_OUT_PER_M) / 1_000_000
        if db is not None and reply.usage:
            db.add_llm_usage(saved["input"], saved["output"], saved["cost"])
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved), encoding="utf-8")
            tmp.replace(path)
        ctx.usage["calls"] += 1
    for k in ("input", "output", "cost"):
        ctx.usage[k] += saved[k]
    if not saved["content"].strip():
        log.warning("empty LLM reply (finish_reason=%s)", saved["finish"])
    return saved["content"]


async def rank(ctx: RankContext, cfg: Config, db: Database | None = None) -> RankResult:
    """Ask the AI editor, retrying a failed call once. Raises NotJudged when
    there is no verdict: signal strength alone cannot tell a good moment, and
    an editor that cannot see the frames is not trusted either. A failure only
    affects this call; the next one sends frames again."""
    if not cfg.env.get("DEEPSEEK_API_KEY"):
        raise NotJudged("DEEPSEEK_API_KEY is not set")
    if (ctx.cache_dir is None and db is not None
            and db.llm_cost_today() >= cfg.settings.rank.daily_cost_cap_usd):
        raise NotJudged("the daily AI budget is spent (rank.daily_cost_cap_usd)")
    with_frames = cfg.settings.rank.send_frames
    if with_frames and not any(Path(path).is_file() for _, path in ctx.frames):
        raise NotJudged("no frames could be read from the footage")

    for attempt in range(2):
        try:
            return await _ask(ctx, cfg, db, with_frames)
        except NotJudged:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
            log.warning("LLM rank failed (attempt %d, %s frames): %s", attempt + 1,
                        "with" if with_frames else "no", error)
            if isinstance(exc, ValueError):     # bad JSON was already retried inside _ask
                break
        if attempt == 0:
            await asyncio.sleep(RETRY_DELAY_S)
    raise NotJudged(error)


async def _ask(ctx: RankContext, cfg: Config, db: Database | None, with_frames: bool) -> RankResult:
    """Triage, then the judge if the moment survives. A drop is a normal result
    with verdict "skip" and a reason."""
    r = cfg.settings.rank
    source = "llm+frames" if with_frames else "llm"
    first = await _call(ctx, cfg, db, with_frames, _template("triage_system.txt"), None,
                        lambda t: Triage(**_json_object(t)), r.triage_max_tokens)
    if first.kind not in KINDS:
        first.kind = "other"
    weak = weak_rating(first, cfg)
    if not ctx.force and (not first.keep or weak):
        reason = first.reason if not first.keep else f"{weak}. {first.reason}"
        return RankResult(what_happens=first.what_happens, verdict="skip", hook=first.hook, payoff=first.payoff,
                          standalone=first.standalone, category=first.kind, payoff_s=first.payoff_s, reason=reason,
                          score=score_of(first.hook, first.payoff, first.standalone), source=f"{source} triage")

    if with_frames and ctx.more_frames and first.payoff_s is not None:
        closer = await asyncio.to_thread(ctx.more_frames, first.payoff_s)
        if closer:
            ctx = replace(ctx, frames=closer)          # usage is shared, so costs still add up
    result = await _call(ctx, cfg, db, with_frames, system_prompt(cfg.category_hints, ctx.category), first,
                         parse_rank_json, r.max_tokens)
    if result.category not in KINDS:
        result.category = first.kind
    result.source = source
    result.score = score_of(result.hook, result.payoff, result.standalone)
    problem = failed_check(result, ctx, cfg)
    if problem and result.verdict.lower() != "skip":
        result.verdict, result.reason = "skip", f"{problem}. {result.reason}"
    return result


async def _call(ctx: RankContext, cfg: Config, db: Database | None, with_frames: bool, system: str,
                triage: Triage | None, parse: Callable, max_tokens: int):
    """One question to the AI, with its own time limit, read by `parse`."""
    timeout = max(cfg.settings.rank.timeout_s, 40.0) if with_frames else cfg.settings.rank.timeout_s
    think = triage is not None and cfg.settings.rank.judge_thinks
    if think:                       # the thinking counts as reply tokens and takes a while
        timeout, max_tokens = max(timeout, 150.0), max_tokens + 6000
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content(ctx, cfg.category_hints, with_frames=with_frames, triage=triage,
                                                 sheet=cfg.settings.rank.contact_sheet)},
    ]
    model = await resolve_model(cfg)
    for attempt in range(2):
        content = await _complete(ctx, cfg, db, dict(
            model=model, messages=messages, temperature=cfg.settings.rank.temperature,
            max_tokens=max_tokens, response_format={"type": "json_object"},
            # DeepSeek models think by default: slow, and the thinking
            # used up the token budget so the answer came back empty.
            extra_body={"thinking": {"type": "enabled" if think else "disabled"}}), timeout)
        try:
            return parse(content)
        except (ValueError, TypeError, ValidationError) as exc:
            log.warning("bad rank JSON (attempt %d): %s", attempt + 1, exc)
            if think:                   # it ran out of room: answer directly this time
                think, max_tokens = False, max_tokens - 6000
            if content:
                messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": "Return valid json only, matching the example."})
    raise ValueError("no valid json after a retry")
