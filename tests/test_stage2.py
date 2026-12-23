"""Stage 2: small talk and lone spikes do not reach the AI, and any kind of
sustained reaction can open a candidate."""
import asyncio

import pytest

from clipforge import evaluate
from clipforge.live_transcript import RollingTranscript
from clipforge.pipeline.transcribe import Word
from test_rework import make_session, say, sup  # noqa: F401
from test_stage0 import api  # noqa: F401
from test_stage1 import iso, labeled  # noqa: F401


def cues(text, gap=0.3):
    t = RollingTranscript()
    say(t, 100, text, gap)
    return [(c.kind, c.phrase) for c in t.find_cues(0, 200)]


def levels(session, chat=0.0, audio=0.0, motion=0.0, at=range(1000, 1005)):
    session.engine.z_scores = lambda sec: (chat, audio, motion) if sec in at else (0.0, 0.0, 0.0)


# ---- finding 8: cues inside ordinary sentences ----------------------------------------

@pytest.mark.parametrize("text", [
    "so let's go to the store after this", "what the guy said was", "clip it to the wall",
    "there is no way to know that yet", "I can't find my keys anywhere", "he said oh no and left the room",
    "oh my god is what she said to him", "you can clip this onto your belt", "I was laughing about it yesterday",
    "what was that movie called again", "bro I was telling him about the car", "so did you see that game last night"])
def test_ordinary_sentences_are_not_cues(text):
    assert cues(text) == []


@pytest.mark.parametrize("text,phrase", [
    ("No way!", "no way"), ("oh my god", "oh my god"), ("no way no way", "no way"), ("bro what was that", "what was that"),
    ("We were driving. Oh my god! Then he left.", "oh my god"), ("Let's go!", "let's go")])
def test_short_reactions_are_cues(text, phrase):
    assert ("reaction", phrase) in cues(text)


@pytest.mark.parametrize("text", ["Clip that!", "yo clip that", "can somebody clip that please", "Chat, clip it."])
def test_asking_for_a_clip_still_counts(text):
    assert any(kind == "clip_request" for kind, _ in cues(text))


def test_a_sentence_cut_by_the_search_window_is_still_a_sentence():
    t = RollingTranscript()
    say(t, 100, "so I told him there is no way to know that yet")
    start = next(w.start for w in t.words if w.w == "no")
    assert t.find_cues(start, start + 0.6) == []


# ---- finding 7: one voice is one signal -------------------------------------------------

def test_loud_small_talk_does_not_pass(sup):
    s = make_session(sup)
    levels(s, audio=6.0)
    say(s.transcript, 1000, "so let's go to the store after this")
    assert s.evidence(1002, now=1030)["passed"] is False


def test_voice_and_words_are_one_group(sup):
    s = make_session(sup)
    levels(s, audio=6.0)
    say(s.transcript, 1001, "oh my god")
    ev = s.evidence(1002, now=1030)
    assert set(ev["kinds"]) == {"speech", "voice"} and ev["passed"] is False
    levels(s, audio=6.0, motion=9.0)
    assert s.evidence(1002, now=1030)["passed"] is True


def test_one_second_of_noise_is_not_a_reaction(sup):
    s = make_session(sup)
    levels(s, audio=3.0, at=[1002])
    assert "voice" not in s.evidence(1002, now=1030)["kinds"]
    levels(s, audio=3.0)
    assert "voice" in s.evidence(1002, now=1030)["kinds"]


# ---- finding 9: viewer clips on a stream with no history ----------------------------------

@pytest.mark.parametrize("viewers,clips,passes", [(500, 2, False), (500, 3, True), (90_000, 3, False), (90_000, 12, True)])
def test_early_viewer_clips_need_three_and_scale_with_the_audience(sup, viewers, clips, passes):
    now = 10_000.0
    s = make_session(sup, now=now)
    s.started, s.status.viewers = now - 200, viewers
    levels(s)
    s.add_viewer_clips([{"id": str(i), "created_at": iso(now - 40 + i), "title": "x"} for i in range(clips)], now)
    assert s.evidence(now - 50, now=now)["passed"] is passes
    assert bool(s.viewer_triggers(now)) is passes


def test_gate_only_eval_is_free(sup, api, labeled):
    api.replies = [RuntimeError("the API must not be called")]
    r = asyncio.run(evaluate.run_eval(sup.cfg, sup.db, gate_only=True))
    assert (r["gate_good"], r["gate_bad"], r["judged"]) == (1, 1, 0) and api.calls == []
    assert r["candidates_per_hour"] == 12        # 2 in a 10-minute recording
    assert "keeps 1/3" in evaluate.report(r) and "Precision" not in evaluate.report(r)


# ---- the detector opens on any sustained reaction -------------------------------------------

@pytest.mark.parametrize("kind", ["chat", "audio", "motion"])
def test_each_signal_can_open_a_candidate_alone(sup, kind):
    s = make_session(sup)
    s.chat_messages = 100
    levels(s, **{kind: 6.0}, at=range(1000, 1006))
    assert any(s.tick(t) for t in range(800, 1040))


def test_a_quiet_stream_opens_nothing(sup):
    s = make_session(sup)
    levels(s, chat=0.4, audio=0.3, motion=0.4, at=range(0, 2000))
    assert not any(s.tick(t) for t in range(800, 1040))
