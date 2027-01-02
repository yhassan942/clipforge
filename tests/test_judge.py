"""Stage 3: the AI's proof, full thoughts, sound in words, two calls, and a
score computed in code."""
import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from clipforge.measure import testset
from clipforge.detect.detector import MomentTrigger
from clipforge.pipeline import proof, sound
from clipforge.pipeline import rank as rank_mod
from clipforge.pipeline.rank import Example, example_lines, transcript_lines
from clipforge.pipeline.transcribe import Word
from clipforge.pipeline.window import full_thought
from test_evidence_and_edit import make_ctx, make_session, sup  # noqa: F401
from test_held_moments_and_text_fit import api  # noqa: F401
from test_replay_labels_eval import T0, add_moment, recording, testset_router

testset_router.__test__ = False


def test_reasons_page_cannot_change_labels_or_show_other_moments(sup, tmp_path):
    good, bad, held, other = (add_moment(sup, tmp_path, T0 + 300 * i, label=l, split=s) for i, (l, s) in enumerate(
        [("good", "tune"), ("bad", "tune"), ("good", "holdout"), ("good", "tune")]))
    path = testset.home(sup.cfg) / "why.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([good, bad, held]))
    app = FastAPI()
    app.include_router(testset_router(sup))
    web = TestClient(app)
    assert web.get("/api/why").json() == [{"id": good, "streamer": "Lacy", "peak": 45.0, "kind": "", "reason": ""}]
    assert web.post(f"/api/why/{good}", json={"kind": "funny", "reason": "his face", "label": "bad"}).status_code == 200
    row = sup.db.get("test_moments", good)
    assert (row["label"], row["kind"], row["reason"]) == ("good", "funny", "his face")
    for i in (bad, held, other):
        assert web.post(f"/api/why/{i}", json={"reason": "x"}).status_code == 404
    assert "worth posting" in web.get("/why").text


# ---- proof ------------------------------------------------------------------------------

def words_at(*lines):
    """(start, "text") lines, 0.3 s per word."""
    return [Word(w, t + i * 0.3, t + i * 0.3 + 0.25) for t, text in lines for i, w in enumerate(text.split())]


WORDS = words_at((2, "So we walked in."), (10, "He threw it on the floor!"), (14, "Security, he's littering."), (20, "Anyway, next one."))


@pytest.mark.parametrize("quote,at,ok", [
    ("He threw it on the floor!", 10.2, True), ("he threw it on the flor", 11.0, True), ("Security, he’s littering", 14, True),
    ("He threw it on the floor!", 25.0, False), ("He punched the guard", 10.2, False), ("", 10.0, False), ("he threw it", None, False)])
def test_a_quote_must_be_in_the_transcript_near_its_time(quote, at, ok):
    assert proof.quote_ok(quote, at, WORDS) is ok


def test_a_frame_only_counts_if_it_was_sent_and_described():
    sent = [5.0, 9.9, 12.0]
    assert proof.check("", None, 10.0, "food lying on the floor", WORDS, sent) == ""
    assert proof.check("", None, 7.5, "food lying on the floor", WORDS, sent) == "no quote or frame backs this up"
    assert proof.check("", None, 10.0, "yes", WORDS, sent)
    assert "not in the transcript" in proof.check("He punched the guard", 10, None, "", WORDS, sent)


# ---- full thoughts ------------------------------------------------------------------------

def test_a_cut_inside_a_sentence_moves_to_its_edges():
    a, b = full_thought(10.9, 14.4, WORDS, 40, min_len=3)
    assert a == pytest.approx(9.88) and 14.8 < b < 15.3        # whole sentences on both sides


def test_a_cut_in_silence_is_left_alone():
    assert full_thought(9.0, 18.0, WORDS, 40) == (9.0, 18.0)


def test_the_cut_keeps_the_payoff_and_the_length_limits():
    a, b = full_thought(10.9, 14.4, WORDS, 40, payoff=14.6, min_len=3)
    assert a <= 14.6 <= b
    assert full_thought(9.0, 18.0, WORDS, 40, max_len=5) is None


def test_a_clip_with_no_clean_edge_is_rejected():
    endless = words_at((0, "and " * 150))
    assert full_thought(12.0, 30.0, endless, 45) is None


# ---- sound in words --------------------------------------------------------------------------

def loudness(**loud):
    audio = {s: -30.0 for s in range(0, 400)}
    audio.update({int(k[1:]): v for k, v in loud.items()})
    return audio


def test_sound_is_described_against_the_streamers_normal():
    scream = loudness(s350=-12.0, s351=-12.0, s352=-13.0)
    text = sound.describe(scream, 350, [])
    assert "18 dB above" in text and "sudden" in text and "about 3 s" in text and "noise" in text
    talk = [Word("no", 350 + i * 0.4, 350.3 + i * 0.4) for i in range(8)]
    assert "words during it" in sound.describe(scream, 350, talk)
    assert "No loud moment" in sound.describe(loudness(), 350, [])
    assert sound.describe({350: -5.0}, 350, []) == ""            # nothing to compare with yet


def test_the_job_carries_the_sound_description(sup):
    s = make_session(sup)
    s.engine.audio = {1000 + k: v for k, v in loudness(s350=-12.0, s351=-12.0).items()}
    job = s.make_job(MomentTrigger(1349, 1350, 1352, 4.0), Path("x.mp4"), 1305.0, {})
    assert "18 dB above" in job.sound


# ---- new held-back moments ---------------------------------------------------------------------

def test_extending_the_set_only_adds_new_channels_to_one_split(sup, tmp_path, monkeypatch):
    old = add_moment(sup, tmp_path)
    info = {"n": {"handle": "NewOne", "streamer": "New One"}, "l": {"handle": "lacy", "streamer": "Lacy"}}
    rec = recording("n", loud=(200, 420), clips=(300, 302, 304), handle="newone")
    monkeypatch.setattr(testset, "recording_info", lambda cfg: info)
    monkeypatch.setattr(testset, "load_recording", lambda n, i, c: rec)
    monkeypatch.setattr(testset, "make_preview", lambda *a: 45.0)
    with pytest.raises(ValueError, match="already"):
        testset.extend(sup.cfg, sup.db, ["l"], 10)
    with pytest.raises(ValueError, match="recordings.json"):
        testset.extend(sup.cfg, sup.db, ["zzz"], 10)
    testset.extend(sup.cfg, sup.db, ["n"], 10)
    new = sup.db.query("SELECT * FROM test_moments WHERE id <> ?", (old,))
    assert {(r["channel"], r["split"], r["label"]) for r in new} == {("newone", "holdout", None)}
    assert {r["origin"] for r in new} == {"viewers", "detector"} and len(new) >= 2
    assert sup.db.get("test_moments", old)["split"] == "tune"


# ---- two calls, and a score computed in code ----------------------------------------------------

TRIAGE = {"what_happens": "He throws his food.", "kind": "drama", "hook": 7, "payoff": 7, "standalone": 7, "keep": True,
          "payoff_s": 10.0, "reason": "r"}
JUDGE = {"what_happens": "He throws his food.", "kind": "drama", "hook": 7, "payoff": 8, "standalone": 7, "verdict": "post",
         "quote": "He threw it on the floor", "quote_s": 10, "test_passed": True, "title": "T", "score": 3, "reason": "good",
         "checks": {"first_line": 2, "one_idea": 2, "clean_end": 1, "no_outside": 1, "length": 1}}


def judged(sup, api, tmp_path, triage=(), judge=(), **ctx_fields):
    api.replies = [json.dumps({**TRIAGE, **dict(triage)}), json.dumps({**JUDGE, **dict(judge)})]
    api.calls.clear()
    ctx = make_ctx(tmp_path)
    ctx.words = WORDS
    for k, v in ctx_fields.items():
        setattr(ctx, k, v)
    return asyncio.run(rank_mod.rank(ctx, sup.cfg)), len(api.calls)


def test_a_good_moment_passes_both_calls_and_code_sets_the_score(sup, api, tmp_path):
    result, calls = judged(sup, api, tmp_path)
    assert (result.verdict, result.category, calls) == ("post", "drama", 2)
    assert result.score == 45 * 0.8 + 30 * 0.7 + 25 * 0.7       # not the 3 the model claimed


@pytest.mark.parametrize("triage,why", [({"keep": False, "reason": "just talk"}, "just talk"),
                                        ({"payoff": 2, "hook": 10, "standalone": 10}, "payoff 2 of 10")])
def test_triage_drops_without_paying_for_the_judge(sup, api, tmp_path, triage, why):
    result, calls = judged(sup, api, tmp_path, triage)
    assert result.verdict == "skip" and why in result.reason and calls == 1
    assert judged(sup, api, tmp_path, triage, force=True)[1] == 2        # a clip the owner asked for goes on


@pytest.mark.parametrize("judge,why", [
    ({"payoff": 3, "hook": 10, "standalone": 10}, "payoff 3 of 10"),
    ({"quote": "He punched the guard"}, "no proof"),
    ({"test_passed": False, "test_note": "stakes unclear"}, "fails the drama test: stakes unclear"),
    ({"checks": {"first_line": 2, "one_idea": 2}}, "stands alone 4 of 10"),
    ({"verdict": "skip", "reason": "nothing lands"}, "nothing lands")])
def test_every_rejection_says_why(sup, api, tmp_path, judge, why):
    result, _ = judged(sup, api, tmp_path, judge=judge)
    assert result.verdict == "skip" and why in result.reason


def test_the_stands_alone_check_is_only_for_funny_and_drama(sup, api, tmp_path):
    assert judged(sup, api, tmp_path, judge={"kind": "skill", "checks": {}})[0].verdict == "post"


def test_the_judge_gets_frames_around_the_payoff(sup, api, tmp_path):
    asked = []

    def closer(t):
        asked.append(t)
        frame = tmp_path / "close.jpg"
        frame.write_bytes((tmp_path / "f0.jpg").read_bytes())
        return [(9.5, frame)]
    frame_proof = {"quote": "", "quote_s": None, "frame_s": 9.5, "frame_shows": "food on the floor"}
    result, _ = judged(sup, api, tmp_path, judge=frame_proof, more_frames=closer)
    assert asked == [10.0] and result.verdict == "post"


def test_examples_of_the_same_kind_come_first():
    ex = [Example(True, "skill", "a"), Example(True, "funny", "b", "his face"), Example(False, "funny", "c")]
    assert example_lines(ex, "funny", 1) == ["APPROVED (his face): b", "REJECTED: c"]


def test_the_transcript_has_one_time_per_line():
    text = transcript_lines(WORDS)
    assert text.splitlines()[:2] == ["[2.0] So we walked in.", "[10.0] He threw it on the floor!"]
    assert text.count("[") == 4


def test_examples_never_come_from_the_judged_channel_or_the_held_back_set(sup, tmp_path):
    from clipforge.pipeline.process import labeled_examples
    for i, (channel, split, label) in enumerate([("lacy", "tune", "good"), ("max", "tune", "bad"), ("ginge", "holdout", "good")]):
        mid = add_moment(sup, tmp_path, T0 + 300 * i, channel=channel, split=split, label=label)
        sup.db.update("test_moments", mid, what_happens=f"{channel} thing")
    assert labeled_examples(sup.db, "lacy") == [Example(False, "other", "max thing")]
    assert {e.text for e in labeled_examples(sup.db)} == {"lacy thing", "max thing"}


def test_a_contact_sheet_replaces_the_separate_frames(tmp_path):
    from PIL import Image
    ctx = make_ctx(tmp_path)
    ctx.frames = []
    for i in range(4):
        Image.new("RGB", (512, 288), (60 * i, 0, 0)).save(tmp_path / f"s{i}.jpg")
        ctx.frames.append((i * 5.0, tmp_path / f"s{i}.jpg"))
    content = rank_mod.user_content(ctx, {}, with_frames=True, sheet=True)
    assert [c["type"] for c in content] == ["text", "text", "image_url"]
    assert "0.0s, 5.0s, 10.0s, 15.0s" in content[1]["text"]
    (tmp_path / "sheet.jpg").write_bytes(rank_mod.contact_sheet(ctx.frames)[0])
    with Image.open(tmp_path / "sheet.jpg") as im:
        assert im.size == (1200, 450)
    (tmp_path / "s1.jpg").write_bytes(b"broken")
    assert rank_mod.contact_sheet(ctx.frames)[1] == [0.0, 10.0, 15.0]       # one bad frame does not sink the rest


def test_a_judge_that_thinks_too_long_answers_directly_on_the_retry(sup, api, tmp_path):
    sup.cfg.settings.rank.judge_thinks = True
    asked, create = [], api.create

    async def spy(**kw):
        asked.append((kw["extra_body"]["thinking"]["type"], kw["max_tokens"]))
        return await create(**kw)
    api.create = spy
    api.replies = [json.dumps(TRIAGE), "", json.dumps(JUDGE)]
    ctx = make_ctx(tmp_path)
    ctx.words = WORDS
    assert asyncio.run(rank_mod.rank(ctx, sup.cfg)).verdict == "post"
    r = sup.cfg.settings.rank
    assert asked == [("disabled", r.triage_max_tokens), ("enabled", r.max_tokens + 6000), ("disabled", r.max_tokens)]


def test_skip_on_the_reasons_page_saves_typed_text():
    from clipforge.measure.label import WHY_PAGE
    assert "if($('why').value.trim()!==all[i].reason)return save()" in WHY_PAGE
