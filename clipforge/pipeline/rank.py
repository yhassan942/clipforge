"""Scores a candidate clip and writes its title, hook and hashtags with an LLM.

DeepSeek speaks the OpenAI wire format, so the regular `openai` SDK is pointed
at DeepSeek's base URL. If the call fails, times out or the daily budget is
spent, a simple heuristic takes over so a clip is never stuck waiting on it.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..config import SHORT_TAGS, Config
from ..db import Database
from ..util.log import get_logger

log = get_logger("rank")

# USD per million tokens for the flash model, peak rate; used only to estimate spend.
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 1.20


class RankResult(BaseModel):
    what_happens: str = ""
    verdict: str = "post"
    start_s: float | None = None
    end_s: float | None = None
    payoff_s: float | None = None
    framing: str | None = ""   # "full": nothing may be cropped off the sides; "center": crop is fine
    score: float = Field(ge=0, le=100)
    hook: float = 5
    payoff: float = 5
    standalone: float = 5
    category: str = "other"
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


@dataclass
class RankContext:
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
    taste: list[str] = field(default_factory=list)
    frames: list[tuple[float, Path]] = field(default_factory=list)   # (snapshot seconds, jpeg)
    context_lines: list[str] = field(default_factory=list)           # what was said before the footage
    viewer_titles: list[str] = field(default_factory=list)           # titles of clips viewers made
    signals: list[str] = field(default_factory=list)                 # evidence, one line each
    strong: bool = False                                             # viewer consensus or "clip that"


def system_prompt(category_hints: dict[str, str], category: str) -> str:
    # The category hint goes in the user message so this system prompt stays
    # byte-identical on every call and DeepSeek's context cache can hit.
    return resources.files("clipforge").joinpath("templates/rank_system.txt").read_text(encoding="utf-8")


def user_prompt(ctx: RankContext, category_hints: dict[str, str]) -> str:
    hint = category_hints.get(ctx.category) or category_hints.get("default", "funny moments")
    word_lines = " ".join(f"[{w.start:.1f}] {w.w}" for w in ctx.words[:600]) or "(no speech detected)"
    chat_lines = "\n".join(ctx.chat_sample[:40]) or "(no chat available)"
    taste = ""
    if ctx.taste:
        taste = "The owner's recent decisions:\n" + "\n".join(ctx.taste) + "\n"
    context = ""
    if ctx.context_lines:
        context = ("What the streamer said in the 2 minutes BEFORE this footage (context only, "
                   "it cannot be in the clip):\n" + "\n".join(ctx.context_lines[-40:]) + "\n")
    viewers = ""
    if ctx.viewer_titles:
        viewers = ("Viewers clipped this themselves. Their clip titles (evidence of what they found "
                   "worth saving; write your own title, never copy theirs):\n"
                   + "\n".join(f"- {t}" for t in ctx.viewer_titles[:8]) + "\n")
    evidence = "\n".join(f"- {line}" for line in ctx.signals) or "- detector peak only"
    frames = ""
    if ctx.frames:
        frames = (f"{len(ctx.frames)} still frames from the footage follow this text, each labeled with its "
                  "time. Use them to see what is on screen (gameplay, a fail, a jump scare, a face).\n")
    return (
        f"Streamer: {ctx.streamer} ({ctx.platform})\n"
        f"Category: {ctx.category or 'unknown'}\n"
        f"Stream title: {ctx.stream_title}\n"
        f"Moment types that do well in this category: {hint}\n"
        f"The footage runs from 0.0s to {ctx.snapshot_dur:.1f}s. The detector's peak is at {ctx.peak_offset_s:.1f}s.\n"
        f"Why this moment was flagged:\n{evidence}\n"
        f"Quality flags: {', '.join(ctx.quality_flags) or 'none'}\n"
        f"{taste}{context}{viewers}"
        f"Transcript of the footage, [seconds] before each word:\n{word_lines}\n"
        f"Chat during the footage, [seconds] before each message:\n{chat_lines}\n"
        f"{frames}"
        "Return the json object now."
    )


def user_content(ctx: RankContext, category_hints: dict[str, str], *, with_frames: bool) -> str | list[dict]:
    """The user message: plain text, or text followed by labeled frames."""
    text = user_prompt(ctx if with_frames else _without_frames(ctx), category_hints)
    if not with_frames or not ctx.frames:
        return text
    parts: list[dict] = [{"type": "text", "text": text}]
    for t, path in ctx.frames:
        try:
            data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        except OSError:
            continue
        parts.append({"type": "text", "text": f"Frame at {t:.1f}s:"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    return parts


def _without_frames(ctx: RankContext) -> RankContext:
    from dataclasses import replace
    return replace(ctx, frames=[])


def parse_rank_json(text: str) -> RankResult:
    """Parse the model's reply. Tolerates code fences and stray text around the object."""
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no json object in reply")
    return RankResult(**json.loads(match.group(0)))


def heuristic_rank(ctx: RankContext) -> RankResult:
    """Fallback when the LLM is unavailable. Without an editor reading the
    transcript there is no way to tell if a moment is good, so only very
    strong signals pass, with a plain template title to rewrite by hand."""
    strong = ctx.strong or ctx.hype_peak >= 6.0
    game = f" in {ctx.category}" if ctx.category else ""
    tag = "#" + re.sub(r"[^a-z0-9]", "", ctx.streamer.lower())
    cat_tag = "#" + re.sub(r"[^a-z0-9]", "", (ctx.category or "clips").lower())
    cat_tag = SHORT_TAGS.get(cat_tag, cat_tag)
    return RankResult(
        score=75 if strong else 40, verdict="post" if strong else "skip", category="other",
        title=(ctx.viewer_titles[0] if ctx.viewer_titles else f"{ctx.streamer} clip{game}")[:100],
        title_options=[], hook_text="", hook_options=[],
        hashtags=[cat_tag, tag, "#clips"], reason="AI editor unavailable; passed on signal strength alone",
        source="heuristic",
    )


_client = None
_model_checked: str | None = None
_vision_ok = True     # turned off for the session if the model refuses images


def _get_client(cfg: Config):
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


def _is_image_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return getattr(exc, "status_code", None) in (400, 415, 422) or any(
        k in text for k in ("image", "vision", "multimodal", "content type", "unsupported"))


async def rank(ctx: RankContext, cfg: Config, db: Database | None = None) -> RankResult:
    """Ask the LLM, with one retry on bad JSON, then fall back to the heuristic.
    Frames go along when the model accepts images; if it refuses them once,
    the rest of the session is text only."""
    global _vision_ok
    if not cfg.env.get("DEEPSEEK_API_KEY"):
        return heuristic_rank(ctx)
    if db is not None and db.llm_cost_today() >= cfg.settings.rank.daily_cost_cap_usd:
        log.warning("daily LLM budget reached; using heuristic ranking")
        return heuristic_rank(ctx)

    with_frames = bool(ctx.frames) and cfg.settings.rank.send_frames and _vision_ok
    try:
        return await _ask(ctx, cfg, db, with_frames)
    except Exception as exc:
        if with_frames and _is_image_error(exc):
            _vision_ok = False
            log.warning("the model refused images (%s); the editor works from text only from now on", exc)
            try:
                return await _ask(ctx, cfg, db, False)
            except Exception as exc2:
                exc = exc2
        log.warning("LLM rank failed: %s", exc)
    return heuristic_rank(ctx)


async def _ask(ctx: RankContext, cfg: Config, db: Database | None, with_frames: bool) -> RankResult:
    timeout = max(cfg.settings.rank.timeout_s, 40.0) if with_frames else cfg.settings.rank.timeout_s
    messages = [
        {"role": "system", "content": system_prompt(cfg.category_hints, ctx.category)},
        {"role": "user", "content": user_content(ctx, cfg.category_hints, with_frames=with_frames)},
    ]
    model = await resolve_model(cfg)
    for attempt in range(2):
        reply = await asyncio.wait_for(
            _get_client(cfg).chat.completions.create(
                model=model, messages=messages, temperature=cfg.settings.rank.temperature,
                max_tokens=cfg.settings.rank.max_tokens, response_format={"type": "json_object"},
                # DeepSeek models think by default: slow, and the thinking
                # used up the token budget so the answer came back empty.
                extra_body={"thinking": {"type": "disabled"}}, timeout=timeout,
            ),
            timeout=timeout + 5,
        )
        if db is not None and reply.usage:
            cost = (reply.usage.prompt_tokens * PRICE_IN_PER_M
                    + reply.usage.completion_tokens * PRICE_OUT_PER_M) / 1_000_000
            db.add_llm_usage(reply.usage.prompt_tokens, reply.usage.completion_tokens, cost)
        content = reply.choices[0].message.content or ""
        if not content.strip():
            log.warning("empty LLM reply (finish_reason=%s)", reply.choices[0].finish_reason)
        try:
            result = parse_rank_json(content)
            result.source = "llm+frames" if with_frames else "llm"
            return result
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            log.warning("bad rank JSON (attempt %d): %s", attempt + 1, exc)
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": "Return valid json only, matching the example."})
    raise ValueError("no valid json after a retry")
