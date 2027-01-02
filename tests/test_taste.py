"""Learning from the owner's approvals and rejections. The AI is fake."""
import asyncio
import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from clipforge.review import dashboard
from clipforge.pipeline import rank as rank_mod
from clipforge.pipeline import process, taste
from clipforge.pipeline.transcribe import Transcript
from test_evidence_and_edit import make_ctx, make_source, sup  # noqa: F401
from test_held_moments_and_text_fit import api  # noqa: F401

RULES = {"wants": [{"rule": "A comeback to chat.", "clips": ["C1", "C2", "G9"], "exceptions": []}],
         "avoids": [{"rule": "A menu changes.", "clips": ["C3", "C4"], "exceptions": ["C1"]}],
         "R1": ["C1", "C2"], "R2": ["C3", "C4"]}        # one reply that answers both calls


def add(sup, status="pending", what="He snaps at chat.", **fields):
    words = [{"w": w, "start": 10 + i, "end": 10.5 + i} for i, w in enumerate("you are wrong about my car".split())]
    return sup.db.insert("clips", **{**dict(streamer="Kai", platform="twitch", handle="kai", start_s=10.0, end_s=20.0, layout="FULLCAM",
                         file_path="gone.mp4", preview_path="gone.mp4", snapshot_path="gone.mp4", score=70, title="T", clip_type="rage",
                         what_happens=what, kind="short", hashtags_json=[], quality_flags_json=[], approval_status=status,
                         transcript_json=words, moment_ts=time.time(), created_at=time.time()), **fields})


def four(sup):
    return [add(sup, s) for s in ("approved", "approved", "rejected", "rejected")]


def test_a_rule_must_be_backed_by_real_choices():
    right, wrong = {"C1", "C2", "C3"}, {"C7", "C8", "C9"}
    keep = lambda *clips: taste.checked(["x"], {"x": list(clips)}, right, wrong)
    assert keep("C1", "C2") == [{"rule": "x", "support": 2, "against": 0}]
    assert not keep("C1", "C99") and not keep("C1", "C1") and not keep("C7", "C8")      # made up, repeated, wrong side
    assert keep("C1", "C2", "C7") and not keep("C1", "C2", "C7", "C8")
    assert not keep("C1", "C2", "C3", "C7", "C8")                                       # true of nearly every clip
    assert taste.checked(["x"], {}, right, wrong) == []
    assert taste._rules("nonsense") == [] == taste._rules([None, {"rule": ""}, {"rule": None}])


def test_the_check_is_blind_and_overrules_the_rule_writer(sup, api):
    four(sup)
    asked, create = [], api.create

    async def spy(**kw):
        asked.append(str(kw["messages"][1]["content"]))
        return await create(**kw)
    api.create = spy
    api.replies = [json.dumps(RULES), json.dumps({"R1": ["C1", "C2", "C3", "C4"], "R2": ["C3", "C4"]})]
    assert asyncio.run(taste.learn(sup.cfg, sup.db)) is True
    rules = taste.load(sup.cfg)["rules"]
    assert rules == {"wants": [], "avoids": [{"rule": "A menu changes.", "support": 2, "against": 0}]}
    assert "APPROVED" in asked[0] and not re.search("APPROVED|REJECTED|reason", asked[1])


def test_it_learns_keeps_history_and_only_updates_after_enough_new_choices(sup, api):
    ids = four(sup)
    assert ids == [1, 2, 3, 4]
    api.replies = [json.dumps(RULES)]
    assert asyncio.run(taste.learn(sup.cfg, sup.db)) is True
    data = taste.load(sup.cfg)
    assert data["rules"]["wants"] == [{"rule": "A comeback to chat.", "support": 2, "against": 0}]
    assert data["rules"]["avoids"][0]["against"] == 0 and len(data["history"]) == 1
    assert data["facts"]["1"]["said"] == "you are wrong about my car" and data["counts"] == {"all": [2, 4]}
    add(sup, "rejected"), add(sup, "approved")
    assert asyncio.run(taste.learn(sup.cfg, sup.db)) is False and len(api.calls) == 2      # 2 new: not yet
    add(sup, "approved")
    assert asyncio.run(taste.learn(sup.cfg, sup.db)) is True and len(api.calls) == 4


@pytest.mark.parametrize("reply", ["not json", '{"wants": [], "avoids": []}', '{"wants": [{"rule": "x", "clips": ["C99"]}]}',
                                   RuntimeError("down")])
def test_a_bad_update_keeps_the_old_rules(sup, api, reply):
    four(sup)
    api.replies = [json.dumps(RULES)]
    asyncio.run(taste.learn(sup.cfg, sup.db))
    before = taste.load(sup.cfg)["rules"]
    api.replies = [reply]
    assert asyncio.run(taste.learn(sup.cfg, sup.db, force=True)) is False
    assert taste.load(sup.cfg)["rules"] == before
    api.replies = [json.dumps(RULES)]
    assert asyncio.run(taste.learn(sup.cfg, sup.db, force=True)) is True        # and it can try again


def test_code_counts_the_tags_and_moves_the_score():
    clips = [{"id": i, "approval_status": "approved" if i < 4 else "rejected"} for i in range(8)]
    facts = {str(i): {"tags": {"on_camera": "yes", "carried_by": "words" if i < 4 else "screen"}} for i in range(8)}
    facts["7"]["tags"]["line"] = "joke"
    counts = taste.tally(clips, facts)
    assert counts["all"] == [4, 8] and counts["carried_by=words"] == [4, 4] and counts["carried_by=screen"] == [0, 4]
    up, why = taste.adjustment({"on_camera": "yes", "carried_by": "words"}, counts)
    down, _ = taste.adjustment({"on_camera": "yes", "carried_by": "screen"}, counts)
    assert 0 < up <= taste.MOST and up == -down and why == "carried by: words (approved 4 of 4)"
    assert taste.adjustment({"line": "joke"}, counts)[0] == 0           # seen once: says nothing
    assert taste.adjustment({}, counts) == (0.0, "") == taste.adjustment({"carried_by": "words"}, {"all": [1, 9]})
    assert taste.adjustment({"carried_by": "screen"}, {"all": [50, 100], "carried_by=screen": [0, 50]})[0] == -taste.MOST


def moment(sup, tmp_path, monkeypatch, moment_ts, **kw):
    """One judged moment, with everything but the taste step faked."""
    seen = {}

    async def rank(ctx, cfg, db):
        seen["notes"] = ctx.notes
        return rank_mod.RankResult(verdict="post", hook=6, payoff=6, standalone=5, score=57, start_s=2, end_s=14, reason="ok")

    async def tag(*a, **k):
        seen["tagged"] = True
        return {"carried_by": "screen"}
    monkeypatch.setattr(process, "rank", rank)
    monkeypatch.setattr(process, "tag_clip", tag)
    monkeypatch.setattr(process, "transcribe", lambda p: Transcript([]))
    job = process.MomentJob(**{**dict(streamer="Kai", platform="twitch", handle="kai", tier=1, category="", stream_title="",
                               moment_ts=moment_ts, snapshot_path=make_source(tmp_path / "s.mp4", 20), peak_offset_s=10,
                               hype_peak=5, chat_z=0, audio_z=0, motion_z=0, chat_sample=[]), **kw.pop("job", {})})
    return asyncio.run(process.judge_moment(job, sup.cfg, sup.db, **kw)), seen


def test_taste_drops_a_clip_but_never_one_you_asked_for_or_an_eval(sup, tmp_path, monkeypatch):
    taste.save(sup.cfg, {"counts": {"all": [5, 10], "carried_by=screen": [0, 5]},
                         "rules": {"wants": [], "avoids": [{"rule": "A menu.", "support": 3, "against": 0}]}})
    j, seen = moment(sup, tmp_path, monkeypatch, 1001)
    assert j.rejected and "your taste -" in j.result.reason and "approved 0 of 5" in j.result.reason and seen["notes"]
    j, seen = moment(sup, tmp_path, monkeypatch, 1000)                  # 1 in 8 is judged without it
    assert not j.rejected and "to test it" in j.result.reason and not seen["notes"] and "tagged" not in seen
    j, _ = moment(sup, tmp_path, monkeypatch, 1001, job={"force": True})
    assert "your taste" not in j.result.reason
    j, seen = moment(sup, tmp_path, monkeypatch, 1001, taste=[])        # eval must not see live choices
    assert not j.rejected and not seen["notes"] and "tagged" not in seen


def test_a_bad_cut_or_layout_does_not_count_against_the_moment(sup, api):
    from clipforge.review.discord_bot import REJECT_REASONS
    assert set(taste.EDIT_REASONS) < set(REJECT_REASONS)           # renaming one must not break this
    four(sup)
    for why in taste.EDIT_REASONS:
        add(sup, "rejected", what=f"Badly made: {why}", reject_reason=why)
    add(sup, "rejected", what="A dull menu.", reject_reason="no payoff")
    api.replies = [json.dumps(RULES)]
    assert asyncio.run(taste.learn(sup.cfg, sup.db)) is True
    data = taste.load(sup.cfg)
    assert data["counts"]["all"] == [2, 5] and data["learned_from"] == 5
    texts = [e.text for e in process.owner_examples(sup.db)]
    assert "A dull menu." in texts and not any(t.startswith("Badly made") for t in texts)
    assert taste.progress(sup.cfg, sup.db)["recent"] == {"approved": 2, "of": 8}       # the score still counts them


def test_it_waits_for_both_kinds_and_ignores_clips_without_a_description(sup, api):
    for _ in range(5):
        add(sup, "rejected"), add(sup, "approved", what="")
    assert asyncio.run(taste.learn(sup.cfg, sup.db)) is False and api.calls == []


def test_the_editor_gets_the_rules(tmp_path):
    ctx = make_ctx(tmp_path)
    assert "learned from clips they watched" not in rank_mod.user_prompt(ctx, {})
    ctx.notes = taste.notes({"wants": [{"rule": "A comeback.", "support": 3, "against": 0}], "avoids": []})
    prompt = rank_mod.user_prompt(ctx, {})
    assert "WANTS: A comeback. (true of 3 of their clips, 0 against)" in prompt and "most like it" in prompt


def test_tapping_on_the_dashboard_teaches_it_and_shows_the_score(sup, api):
    ids = [add(sup) for _ in range(4)]
    api.replies = [json.dumps(RULES)]
    with TestClient(dashboard.create_app(sup)) as web:
        page = web.get("/").text
        assert "__REASONS__" not in page and "no payoff" in page
        for i in ids[:2]:
            assert web.post(f"/api/clips/{i}/approve").status_code == 200
        assert web.post(f"/api/clips/{ids[2]}/reject", params={"reason": "made up"}).status_code == 422
        assert web.post(f"/api/clips/{ids[2]}/reject", params={"reason": "no payoff"}).status_code == 200
        assert web.post(f"/api/clips/{ids[3]}/reject").status_code == 200
        end = time.time() + 20
        while time.time() < end and not (status := web.get("/api/status").json())["learning"]["rules"]:
            time.sleep(0.1)
    assert status["learning"]["recent"] == {"approved": 2, "of": 4}
    assert status["learning"]["rules"]["wants"][0]["rule"] == "A comeback to chat."
    assert sup.db.get("clips", ids[2])["reject_reason"] == "no payoff"
    clip = sup.db.get("clips", ids[2])
    assert re.search(r"REJECTED.*Owner's reason: no payoff", taste.describe(clip, taste.facts_of(clip)), re.S)
