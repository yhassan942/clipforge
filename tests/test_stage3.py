"""Stage 3: the AI's proof, full thoughts, sound in words, two calls, and a
score computed in code."""
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from clipforge import testset
from clipforge.detect import MomentTrigger
from clipforge.pipeline import proof, sound
from clipforge.pipeline.transcribe import Word
from clipforge.pipeline.window import full_thought
from test_rework import make_session, sup  # noqa: F401
from test_stage1 import T0, add_moment, recording, testset_router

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
