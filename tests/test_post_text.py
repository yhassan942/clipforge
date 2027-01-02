"""Hook, title, caption and hashtags: the checks, the rewrite, the fallback and
what each platform gets. The AI is a fake."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from clipforge import config as config_module
from clipforge.pipeline import package
from clipforge.pipeline import rank as rank_mod
from clipforge.posting.bundle import build_caption, hashtags_for

GOOD = {"hook": "He tried the taxpayer excuse", "title": "Kai Cenat Tells A Cop He Is A Taxpayer",
        "caption": "he had a whole speech ready for this cop. he got four words in.",
        "tiktok": "kai really thought paying taxes was a get out of jail free card",
        "topics": ["#gta6", "#policechase", "#funnymoments", "#fyp"]}
SOURCE = "Streamer: Kai Cenat What happens: Kai talks to a cop. He owes $700K. Said: officer i am a taxpayer"


@pytest.fixture()
def cfg():
    config_module.get_config.cache_clear()
    cfg = config_module.get_config()
    cfg.env["DEEPSEEK_API_KEY"] = "test"
    yield cfg
    config_module.get_config.cache_clear()


@pytest.mark.parametrize("change, part", [
    ({"hook": "He has a plan to fix the"}, "hook"), ({"hook": "one two three four five six seven eight"}, "hook"),
    ({"title": "T" * 71}, "title"), ({"caption": "Wait for it, this one is a really good clip to watch"}, "caption"),
    ({"caption": GOOD["title"] + "!!"}, "caption"), ({"caption": GOOD["caption"] + " #fyp"}, "caption"),
    ({"caption": "he owes them $900 and he thinks a speech is going to fix that"}, "caption"),
    ({"caption": "a thousand people watched him try this speech on a cop"}, "caption"),
    ({"caption": "he had a whole speech ready and then Drake showed up to help"}, "caption"),
    ({"title": "This Cop Was Not Ready For The Taxpayer Speech By Kai Cenat"}, "title"),
    ({"title": "Kai Cenat Tells Drake He Is A Taxpayer", "names": ["Drake"]}, "title"),
    ({"hook": "He called Drake about it"}, "hook"),
    ({"tiktok": GOOD["caption"]}, "tiktok"), ({"tiktok": "he really thought paying taxes was a get out of jail free card"}, "tiktok"),
    ({"tiktok": "he really thought that paying his taxes every single year was going to be a get out of jail free card, oh kai"}, "tiktok"),
    ({"tiktok": GOOD["tiktok"] + " #fyp"}, "tiktok"),
    ({"topics": ["#fyp", "#viral", "#gta6"]}, "topics")])
def test_each_rule_catches_its_mistake(change, part):
    assert package.problems(GOOD, "Kai Cenat", SOURCE) == {}
    assert part in package.problems({**GOOD, **change}, "Kai Cenat", SOURCE)


def write(cfg, monkeypatch, replies):
    asked = []

    async def create(**kw):
        asked.append(kw["messages"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=NS(content=json.dumps(reply)), finish_reason="stop")], usage=None)
    monkeypatch.setattr(rank_mod, "_client", NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(rank_mod, "_model_checked", "deepseek-flash")
    made = asyncio.run(package.write(
        cfg, None, streamer="Kai Cenat", category="Grand Theft Auto VI", stream_title="", kind="funny",
        what_happens="Kai talks to a cop.", said="officer i am a taxpayer. he says he is", before="",
        fallback={"hook": "Kai has a plan to fix the", "title": "Kai Meets A Cop", "hashtags": ["#justchatting", "#cops"]}))
    return made, asked


def test_a_broken_rule_gets_one_rewrite(cfg, monkeypatch):
    made, asked = write(cfg, monkeypatch, [{**GOOD, "hook": "He has a plan to"}, GOOD])
    assert len(asked) == 2 and "hook stops in the middle" in asked[1][-1]["content"]
    assert made["hook"] == GOOD["hook"] and made["caption"] == GOOD["caption"]
    assert made["tiktok"] == GOOD["tiktok"] and made["flags"] == []
    assert made["hashtags"] == ["#kaicenat", "#gta6", "#policechase", "#funnymoments"]


def test_what_still_fails_after_the_rewrite_is_flagged(cfg, monkeypatch):
    bad = {**GOOD, "hook": "He has a plan to"}
    made, asked = write(cfg, monkeypatch, [{**bad, "caption": "short"}, bad])
    assert len(asked) == 2 and made["caption"] == GOOD["caption"]
    assert made["flags"] == ["words: hook stops in the middle of a sentence"]


def test_a_part_that_passed_once_is_not_flagged(cfg, monkeypatch):
    made, _ = write(cfg, monkeypatch, [{**GOOD, "hook": "He has a plan to"}, {**GOOD, "title": "x"}])
    assert made["title"] == GOOD["title"] and made["hook"] == GOOD["hook"] and made["flags"] == []


def test_a_name_from_the_config_that_nobody_said_is_caught():
    title = {**GOOD, "title": "Kai Cenat Calls IShowSpeed A Taxpayer"}
    assert "title" in package.problems(title, "Kai Cenat", SOURCE, names=["IShowSpeed"])
    assert package.problems(title, "Kai Cenat", SOURCE + " IShowSpeed", names=["IShowSpeed"]) == {}


def test_search_words():
    assert package.search_words("Kai Cenat", "Grand Theft Auto VI") == ["kai cenat", "kai", "cenat", "gta 6"]
    assert "hasan" in package.search_words("HasanAbi", "Just Chatting") and package.search_words("xQc") == ["xqc"]


def test_without_an_answer_the_editors_words_are_used_but_not_half_a_hook(cfg, monkeypatch):
    made, _ = write(cfg, monkeypatch, [RuntimeError("down")])
    assert made == {"hook": "", "title": "Kai Meets A Cop", "caption": "", "tiktok": "",
                    "hashtags": ["#kaicenat", "#gta6", "#cops"], "flags": ["words: not checked, the AI gave no answer"]}


def test_a_game_nobody_named_is_not_tagged(cfg, monkeypatch):
    made, _ = write(cfg, monkeypatch, [{**GOOD, "topics": ["#fallguys", "#police", "#cops", "#speech"]}])
    assert "#fallguys" not in made["hashtags"]


def test_each_platform_gets_its_own_hashtags(cfg):
    clip = {"title": "T", "caption": "c", "streamer": "nobody", "handle": "n",
            "hashtags": ["#kaicenat", "#gta6", "#policechase", "#cops", "#speech"]}
    assert hashtags_for(clip, cfg, "tiktok") == ["#fyp", "#viral", "#kaicenat", "#gta6", "#policechase"]
    assert len(hashtags_for(clip, cfg, "instagram")) == 5 and "#fyp" not in hashtags_for(clip, cfg, "instagram")
    youtube = hashtags_for(clip, cfg, "youtube")
    assert youtube[:3] == ["#kaicenat", "#gta6", "#policechase"] and "#shorts" in youtube and 10 <= len(youtube) <= 12
    assert build_caption(clip, cfg).startswith("c\n") and build_caption({**clip, "caption": None}, cfg).startswith("T\n")


def test_tiktok_and_instagram_get_their_own_caption(cfg):
    clip = {"title": "T", "caption": "for insta", "tiktok_caption": "for tiktok", "streamer": "nobody", "handle": "n", "hashtags": []}
    assert build_caption(clip, cfg, "tiktok").startswith("for tiktok")
    assert build_caption(clip, cfg, "instagram").startswith("for insta") and build_caption(clip, cfg, "youtube").startswith("for insta")
    assert build_caption({**clip, "tiktok_caption": None}, cfg, "tiktok").startswith("for insta")


def test_names_are_spelled_the_way_their_owner_does():
    assert package.spell("plaqueBoyMax met ISHOWSPEED", ["PlaqueBoyMax", "IShowSpeed"]) == "PlaqueBoyMax met IShowSpeed"
    assert package.spell("plaqueboymax lost it", ["PlaqueBoyMax"]) == "plaqueboymax lost it"


def test_a_name_said_as_one_word_is_not_made_up():
    made = {**GOOD, "hook": "It was Roller Coaster Tycoon"}
    assert "hook" in package.problems(made, "Kai Cenat", SOURCE)
    assert package.problems(made, "Kai Cenat", SOURCE + " it is rollercoaster tycoon") == {}


def test_a_misheard_full_name_is_respelled():
    people = package.full_names("Hasan hears a man say he would vote against Hakeem Jeffries today.")
    assert people == [("Hakeem", "Jeffries")]
    assert package.respell("against hachim jeffries", people) == "against hakeem jeffries"
    assert package.respell("Hakeem Jefferies did", people) == "Hakeem Jeffries did"
    for fine in ("hasan jeffries", "the jeffries vote", "hakeem did it", "hakeem jumps", "hakeem jokes"):
        assert package.respell(fine, people) == fine
    others = [("Breaking", "Points"), ("Burger", "King"), ("Mountain", "Dew")]
    for fine in ("brownie points", "bring king", "burger kong", "morning dew", "mountain dog"):
        assert package.respell(fine, others) == fine


def test_a_misspelled_hashtag_is_fixed_from_the_clip():
    source = "The whole system is actually RollerCoaster Tycoon. Four clones attack a skeleton."
    assert package.respell_tag("#rollercostertycoon", source) == "#rollercoastertycoon"
    for fine in ("#capitalism", "#clone", "#skeletons", "#rollercoaster"):
        assert package.respell_tag(fine, source) == fine


def test_he_or_she_must_be_said_in_the_clip(cfg, monkeypatch):
    assert package.guessed_gender("She asked two bikers", "do you like our bikes") == "she"
    assert package.guessed_gender("She asked two bikers", "look at her bike") == ""
    assert package.guessed_gender("they lost the theme", "") == ""
    made, asked = write(cfg, monkeypatch, [{**GOOD, "hook": "She tried the taxpayer excuse"}, GOOD])
    assert 'says "she"' in asked[1][-1]["content"] and made["hook"] == GOOD["hook"] and made["flags"] == []
