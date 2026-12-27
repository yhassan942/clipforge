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
from clipforge.publish import build_caption, hashtags_for

GOOD = {"hook": "He tried the taxpayer excuse", "title": "Kai Cenat Tells A Cop He Is A Taxpayer",
        "caption": "he had a whole speech ready for this cop. he got four words in.",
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
        what_happens="Kai talks to a cop.", said="officer i am a taxpayer", before="",
        fallback={"hook": "Kai has a plan to fix the", "title": "Kai Meets A Cop", "hashtags": ["#justchatting", "#cops"]}))
    return made, asked


def test_a_broken_rule_gets_one_rewrite(cfg, monkeypatch):
    made, asked = write(cfg, monkeypatch, [{**GOOD, "hook": "He has a plan to"}, GOOD])
    assert len(asked) == 2 and "hook stops in the middle" in asked[1][-1]["content"]
    assert made["hook"] == GOOD["hook"] and made["caption"] == GOOD["caption"]
    assert made["hashtags"] == ["#kaicenat", "#gta6", "#policechase", "#funnymoments"]


def test_without_an_answer_the_editors_words_are_used_but_not_half_a_hook(cfg, monkeypatch):
    made, _ = write(cfg, monkeypatch, [RuntimeError("down")])
    assert made == {"hook": "", "title": "Kai Meets A Cop", "caption": "", "hashtags": ["#kaicenat", "#gta6", "#cops"]}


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
