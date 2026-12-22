"""Scores a candidate clip and writes its title, hook and hashtags with an LLM.

DeepSeek speaks the OpenAI wire format, so the regular `openai` SDK is pointed
at DeepSeek's base URL. If the call fails, times out or the daily budget is
spent, NotJudged is raised and the supervisor holds the moment for a retry.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..config import Config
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
    cache_dir: Path | None = None                                    # tests only: reuse stored replies
    usage: dict = field(default_factory=lambda: {"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})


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


class NotJudged(Exception):
    """The AI editor gave no verdict. The moment must wait or expire, never render."""


_client = None
_model_checked: str | None = None
RETRY_DELAY_S = 2.0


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
    timeout = max(cfg.settings.rank.timeout_s, 40.0) if with_frames else cfg.settings.rank.timeout_s
    messages = [
        {"role": "system", "content": system_prompt(cfg.category_hints, ctx.category)},
        {"role": "user", "content": user_content(ctx, cfg.category_hints, with_frames=with_frames)},
    ]
    model = await resolve_model(cfg)
    for attempt in range(2):
        content = await _complete(ctx, cfg, db, dict(
            model=model, messages=messages, temperature=cfg.settings.rank.temperature,
            max_tokens=cfg.settings.rank.max_tokens, response_format={"type": "json_object"},
            # DeepSeek models think by default: slow, and the thinking
            # used up the token budget so the answer came back empty.
            extra_body={"thinking": {"type": "disabled"}}), timeout)
        try:
            result = parse_rank_json(content)
            result.source = "llm+frames" if with_frames else "llm"
            return result
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            log.warning("bad rank JSON (attempt %d): %s", attempt + 1, exc)
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": "Return valid json only, matching the example."})
    raise ValueError("no valid json after a retry")
