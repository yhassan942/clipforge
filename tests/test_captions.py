"""On-screen captions: names, unclear words, timing, and cutting fillers."""
from __future__ import annotations

import asyncio
import json
import re

import pytest

from clipforge import config as config_module
from clipforge.pipeline.names import fix_names, known_names
from clipforge.pipeline.transcribe import Transcript, Word
from clipforge.render.captions import JOINED_CHARS, JOINED_WORDS, apply_glossary, build_ass, chunk_words, readable_chunks
from clipforge.render.edit import Piece, find_fillers, map_words, plan_edit, wasted_words


@pytest.fixture()
def cfg():
    config_module.get_config.cache_clear()
    yield config_module.get_config()
    config_module.get_config.cache_clear()


def say(text: str, at: float = 0.0, each: float = 0.3, prob: float = 0.9) -> list[Word]:
    """Words one after another without a pause; "|" is a pause of a second."""
    out, t = [], at
    for w in text.split():
        if w == "|":
            t += 1.0
            continue
        out.append(Word(w, round(t, 3), round(t + each, 3), prob))
        t += each
    return out


def text(words: list[Word]) -> str:
    return " ".join(w.w for w in words)


# ---- names ----

NAMES = ["Lacy", "Kai Cenat", "IShowSpeed", "CaseOh", "Grand Theft Auto VI", "GTA 6", "LIRIK", "xQc"]


@pytest.mark.parametrize("heard, right", [
    ("yo Lacey, come here", "yo Lacy, come here"), ("that is Lacey's car", "that is Lacy's car"),
    ("shout out Kai Sinat bro", "shout out Kai Cenat bro"), ("I saw Sinat today", "I saw Cenat today"),
    ("Lacey is here", "Lacy is here"), ("we love case oh man", "we love CaseOh man"),
    ("watching I Show Speed now", "watching IShowSpeed now")])
def test_a_misheard_name_is_fixed(heard, right):
    assert text(fix_names(say(heard), NAMES)) == right


@pytest.mark.parametrize("heard", [
    "that dress is lacy and nice", "just in case, oh my god", "in case | oh no", "my friend Casey said so",
    "the Lakers won", "Lazy people do that", "Kai Cenat is live", "he plays GTA 6 a lot", "I like Lucy a lot"])
def test_other_words_are_left_alone(heard):
    assert text(fix_names(say(heard), NAMES)) == text(say(heard))


def test_a_name_does_not_swallow_the_next_word():
    words = [Word("Kai Cenat", 0, 0.5, 1.0), Word("okay", 0.5, 0.8)]
    assert fix_names(words, NAMES) == words


def test_a_word_that_could_be_two_names_is_left_alone():
    assert text(fix_names(say("ask Lacey now"), ["Lacy", "Laci"])) == "ask Lacey now"


def test_a_fixed_name_keeps_its_time_and_is_trusted():
    fixed = fix_names(say("yo Kai Sinat hi", at=5.0, prob=0.05), NAMES)
    assert (fixed[1].start, fixed[1].end, fixed[1].prob) == (5.3, 5.9, 1.0) and fixed[0].prob == 0.05


def test_names_come_only_from_the_config_title_and_category(cfg):
    names = known_names(cfg, streamer="Lacy", stream_title="CHILL DAY w/ @Ronaldo and chat | drama with the boys",
                        category="Grand Theft Auto VI")
    assert names[0] == "Lacy" and {"Ronaldo", "GTA 6", "Kai Cenat"} <= set(names)
    assert not {"the", "boys", "drama", "chat", "CHILL"} & set(names)
    assert "Just Chatting" not in known_names(cfg, category="Just Chatting")


def test_the_glossary_keeps_punctuation():
    assert text(apply_glossary(say("hey kai sinat, hi"), {"kai sinat": "Kai Cenat"})) == "hey Kai Cenat, hi"


# ---- unclear words ----

def shown(ass: str) -> str:
    return re.sub(r"\{[^}]*\}", "", " ".join(l.split(",,", 2)[-1] for l in ass.splitlines() if ",Cap," in l and "Style:" not in l))


def test_words_the_transcriber_guessed_at_are_left_out():
    words = say("this is") + [Word("blorp", 0.6, 0.9, 0.05)] + say("fine", at=0.9)
    args = dict(clip_start=0.0, clip_end=5.0, layout="FULLCAM")
    assert "BLORP" not in shown(build_ass(words, **args, min_prob=0.15))
    assert "BLORP" in shown(build_ass(words, **args)) and "FINE" in shown(build_ass(words, **args, min_prob=0.15))


def test_confidence_is_saved_and_survives_the_edit():
    row = Transcript(say("hi", prob=0.4)).to_json()[0]
    assert row["prob"] == 0.4
    assert map_words(say("hi", prob=0.4), [Piece(0, 1)])[0].prob == 0.4


def test_a_rerender_captions_the_same_words(cfg, monkeypatch, tmp_path):
    from clipforge.pipeline import process
    got = {}

    class Stop(Exception):
        pass

    def compose(snapshot, start, end, words, *a, **k):
        got["words"] = words
        raise Stop
    monkeypatch.setattr(process, "compose", compose)
    monkeypatch.setattr(process.ff, "probe", lambda p: {"duration": 20.0})
    clip = {"id": 1, "snapshot_path": "x.mp4", "start_s": 0, "end_s": 10, "hook_text": "", "file_path": "y.mp4", "layout": "FULLCAM",
            "handle": "x", "moment_ts": 1, "edit": [{"src_a": 0, "src_b": 10}],
            "transcript": [{"w": "old", "start": 0, "end": 1}, {"w": "new", "start": 1, "end": 2, "prob": 0.05}]}
    with pytest.raises(Stop):
        asyncio.run(process._rerender(clip, cfg, None))
    assert [w.prob for w in got["words"]] == [1.0, 0.05]        # clips from before show every word


# ---- timing ----

def times(ass: str) -> list[tuple[float, float]]:
    def s(x):
        h, m, sec = x.split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    return [(s(l.split(",")[1]), s(l.split(",")[2])) for l in ass.splitlines() if l.startswith("Dialogue: 1")]


def test_a_caption_that_would_flash_is_joined_to_its_neighbour():
    words = say("Yes, W. he is so good at this game", each=0.15)
    assert min(b[0].start - a[0].start for a, b in zip(chunk_words(words), chunk_words(words)[1:])) < 0.2
    chunks = readable_chunks(words)
    assert all(b[0].start - a[0].start >= 0.5 for a, b in zip(chunks, chunks[1:]))
    assert all(len(c) <= JOINED_WORDS and len(text(c)) <= JOINED_CHARS for c in chunks)
    assert [w for c in chunks for w in c] == words


def test_no_word_shows_across_a_pause():
    words = [Word("No.", 0, 0.2), Word("What", 0.6, 0.8)]
    assert len(readable_chunks(words)) == 2


def test_captions_start_with_the_word_and_do_not_linger():
    got = times(build_ass([Word("hey", 1.0, 1.3), Word("later", 6.0, 6.1)], clip_start=0, clip_end=10, layout="FULLCAM"))
    assert got == [(1.0, 1.8), (6.0, 6.7)]          # half a second after the word, or 0.7 s in all


# ---- fillers and repeats ----

@pytest.mark.parametrize("heard, kept", [
    ("so um I think", "so I think"), ("Uh, what is that", "what is that"),
    ("I'm not I'm not going there", "I'm not going there"), ("I I I think so", "I think so"),
    ("That's a, that's a, that's a lot", "that's a lot"), ("the the car", "the car"), ("wh- what is it", "what is it")])
def test_fillers_and_restarts_are_found(heard, kept):
    words = say(heard)
    gone = {k for i, j in wasted_words(words) for k in range(i, j)}
    assert text([w for k, w in enumerate(words) if k not in gone]) == kept


@pytest.mark.parametrize("heard", [
    "No. No. No. I can not", "Go, go, go, go!", "literally tells you you have to", "chat, chat, what is it", "I can't I can't",
    "It's cute. It's cute.", "I can't, I can't. he said", "my bad. My bad, my boy", "I | I think", "hmm oh ah", "very very good",
    "it's over it's over it's over now man", "just go just go now"])
def test_rhythm_and_reactions_are_kept(heard):
    assert wasted_words(say(heard)) == []


def test_a_filler_is_cut_only_where_the_sound_dips():
    words = say("so I think um we should go")           # "um" is 0.9 to 1.2
    assert find_fillers(0, 10, words, [(0.88, 0.92), (1.18, 1.25)]) == [(0.9, 1.21)]
    assert find_fillers(0, 10, words, [(0.88, 0.92)]) == [] and find_fillers(0, 10, words, []) == []


def test_nothing_is_cut_near_the_payoff():
    words, dips = say("so I think um we should go", at=10), [(10.0, 20.0)]
    kept = dict(cold_open=False, zoom=False, min_len=3, dips=dips)
    assert len(plan_edit(9, 25, words, [], 20.0, **kept)) == 2
    assert len(plan_edit(9, 25, words, [], 11.5, **kept)) == 1


def test_fillers_respect_the_shortest_clip():
    words = say("so I think um we should go", at=10)
    assert len(plan_edit(9, 17.1, words, [], None, cold_open=False, zoom=False, min_len=8, dips=[(10.0, 20.0)])) == 1


def test_a_filler_next_to_a_pause_is_one_cut():
    words = say("so I think um", at=10) + say("we should go", at=13)
    pieces = plan_edit(9, 25, words, [(11.2, 13.0)], None, cold_open=False, zoom=False, dips=[(10.0, 13.1)])
    assert len(pieces) == 2 and pieces[0].src_b == 10.9 and pieces[1].src_a == 13.0


def test_a_cut_word_leaves_no_caption_behind():
    out = map_words(say("I I think"), [Piece(0, 0.05), Piece(0.3, 0.9)])
    assert text(out) == "I think" and out[0].start == 0.05


def test_a_word_across_a_zoom_is_captioned_once():
    out = map_words(say("hello there"), [Piece(0, 0.15), Piece(0.15, 1.0, 1.12)])
    assert text(out) == "hello there" and (out[0].start, out[0].end) == (0.0, 0.3)


def test_a_word_with_hardly_any_length_is_still_captioned():
    out = map_words([Word("a", 1.0, 1.0), Word("b", 1.02, 1.3)], [Piece(0, 1.0), Piece(1.0, 2.0)])
    assert text(out) == "a b"


# ---- random speech: what must always hold ----

VOCAB = "um uh I I'm not the a and no. No. go, go that's you bro, what? wh- what Lacey Kai Sinat okay really scooter".split()


def random_speech(seed: int) -> list[Word]:
    import random
    r = random.Random(seed)
    t, out = r.uniform(0, 2), []
    for _ in range(r.randint(1, 90)):
        length = r.choice([0.0, 0.02, 0.08, 0.15, 0.3, 0.6])
        out.append(Word(r.choice(VOCAB), round(t, 3), round(t + length, 3), r.choice([0.02, 0.3, 0.9, 1.0])))
        t += length + r.choice([0, 0, 0, 0.05, 0.2, 0.5, 1.5])
    return out


def random_plan(seed: int, words: list[Word]) -> tuple[float, float, list[Piece]]:
    import random
    r = random.Random(seed + 1000)
    start, end = 0.0, words[-1].end + 1
    dips, t = [], 0.0
    while t < end:
        dips.append((round(t, 3), round(t + r.uniform(0.04, 0.4), 3)))
        t += r.uniform(0.1, 1.0)
    plan = plan_edit(start, end, words, [d for d in dips if d[1] - d[0] > 0.3], r.choice([None, end / 2, end - 1]),
                     min_len=r.choice([3, 8]), dips=dips)
    return start, end, plan


@pytest.mark.parametrize("seed", range(60))
def test_any_edit_keeps_its_limits(seed):
    words = random_speech(seed)
    start, end, plan = random_plan(seed, words)
    main = [p for p in plan if p.source == "main"]
    assert all(p.length >= 0.1 for p in plan)
    assert all(a.src_b <= b.src_a + 0.002 for a, b in zip(main, main[1:]))         # in order, nothing plays twice
    # A sliver under 0.1 s may be dropped on top of what the budget allows.
    assert sum(p.length for p in main) >= (end - start) * 0.6 - 0.1 * len(plan) - 0.01
    mapped = map_words(words, main)
    assert len(mapped) <= len(words)                    # never captioned twice
    assert all(w.end >= w.start for w in mapped)
    assert mapped == sorted(mapped, key=lambda w: w.start)


@pytest.mark.parametrize("seed", range(60))
def test_any_speech_gives_captions_on_time_one_at_a_time(seed):
    words = random_speech(seed)
    length = words[-1].end + 0.4
    ass = build_ass(words, clip_start=0, clip_end=length, layout="FULLCAM", min_prob=0.15)
    got = times(ass)
    clear = [w for w in words if w.prob >= 0.15]
    assert all(a < b for a, b in got) and all(b <= length + 0.01 for _, b in got)
    assert all(a[1] <= b[0] + 0.011 for a, b in zip(got, got[1:]))                  # never two at once
    starts = [w.start for w in clear]
    assert all(min(abs(a - s) for s in starts) <= 0.011 for a, _ in got)            # each starts with a word
    for w in clear:                                     # every clear word is on screen when it is said
        said_at = w.start
        assert any(a - 0.011 <= said_at < b + 0.011 for a, b in got), w
    for w in readable_chunks(clear):
        assert w


@pytest.mark.parametrize("seed", range(40))
def test_fixing_names_never_loses_time_and_settles(seed):
    words = random_speech(seed)
    once = fix_names(words, NAMES)
    assert fix_names(once, NAMES) == once               # a re-render changes nothing more
    if words:
        assert (once[0].start, once[-1].end) == (words[0].start, words[-1].end)
    assert "Lacey" not in text(once)


def test_empty_and_odd_input():
    assert fix_names([], NAMES) == [] and wasted_words([]) == [] and readable_chunks([]) == [] and map_words([], [Piece(0, 1)]) == []
    assert text(fix_names(say("보여 ... - 25!"), NAMES)) == "보여 ... - 25!"
    assert text(fix_names(say("Lacey is"), [])) == "Lacey is"


# ---- the paths around it ----

def test_a_cut_lands_inside_the_dip_not_on_its_edge():
    words = say("so I think um we should go")
    (c0, c1), = find_fillers(0, 10, words, [(0.8, 0.88), (1.22, 1.4)])
    assert (c0, c1) == (0.85, 1.25)


@pytest.mark.parametrize("on", [True, False])
def test_fillers_can_be_switched_off(cfg, monkeypatch, on):
    from pathlib import Path
    from clipforge.pipeline import process
    monkeypatch.setattr(process.ff, "quiet_intervals", lambda p, **k: [])
    monkeypatch.setattr(process.ff, "sound_dips", lambda p, *, start, duration, below_db: [(0, duration)])
    monkeypatch.setattr(cfg.settings.edit, "cut_fillers", on)
    plan = asyncio.run(process.build_edit(Path("x.mp4"), 9, 25, say("so I think um we should go", at=10), None, cfg))
    assert len(plan) == (2 if on else 1)


def test_an_old_database_gets_the_new_column(tmp_path):
    import sqlite3
    from clipforge.db import Database
    path = tmp_path / "old.db"
    Database(path).conn.close()
    old = sqlite3.connect(path)
    old.execute("ALTER TABLE clips DROP COLUMN tiktok_caption")
    old.execute("INSERT INTO clips (streamer, title, caption) VALUES ('x', 'T', 'kept')")
    old.commit()
    old.close()
    row = Database(path).query("SELECT * FROM clips")[0]
    assert row["caption"] == "kept" and row["tiktok_caption"] is None


def test_instagram_gets_its_own_text_in_discord(cfg, tmp_path):
    from types import SimpleNamespace as NS
    from clipforge.review.discord_bot import ApprovalBot
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    sent = []

    class Channel:
        async def send(self, content, **k):
            sent.append(content)

    async def run(platforms):
        bot = ApprovalBot(cfg, None)
        bot.enabled = True
        bot.ready.set()

        async def channel():
            return Channel()
        bot._channel = channel
        await bot.send_bundle({"id": 1}, {"video": video, "phone_video": video, "caption": "for tiktok", "instagram": "for insta",
                                          "youtube": "yt"}, [{"platform": p} for p in platforms], [])
    asyncio.run(run(["tiktok", "instagram"]))
    assert "for tiktok" in sent[0] and "for insta" in sent[1] and len(sent) == 2
    sent.clear()
    asyncio.run(run(["tiktok"]))
    assert len(sent) == 1


def test_a_dip_is_measured_against_the_speech_next_to_it():
    import numpy as np
    from clipforge.util.ffmpeg import dips_from_samples
    rate = 16000
    sound = np.random.default_rng(1).normal(0, 0.1, rate * 6).astype(np.float32)
    sound[rate * 1: rate * 1 + 1600] *= 0.05            # a real gap between two words
    sound[rate * 3:] *= 0.3                             # someone talks more softly: not a dip
    dips = dips_from_samples(sound, rate)
    assert len(dips) == 1 and abs(dips[0][0] - 1.0) < 0.03 and abs(dips[0][1] - 1.1) < 0.03
    assert dips_from_samples(np.ones(rate, np.float32) * 0.1, rate) == [] and dips_from_samples(np.zeros(5, np.float32), rate) == []
