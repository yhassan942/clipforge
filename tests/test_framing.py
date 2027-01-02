"""Stage 4: phone framing. One test or more per rule."""
from __future__ import annotations

import asyncio
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from clipforge.pipeline import look, process
from clipforge.pipeline.transcribe import Word
from clipforge.render import check, compose as compose_mod
from clipforge.render.captions import CAP_HALF, CARD_ROOM, TextPlace, build_ass, place_text
from clipforge.render.edit import MIN_BEAT, STYLES, Piece, add_beats, output_duration, pick_style, plan_edit
from clipforge.render.facecam import FaceResult, cam_box, classify_faces
from clipforge.render.framing import FULL, crop_center, plan_framing
from clipforge.render.render import (TOP_H, _facecam_crop, face_in_output, output_box, screen_window)
from clipforge.util import ffmpeg as ff

needs_ffmpeg = pytest.mark.skipif(not ff.have("ffmpeg"), reason="needs ffmpeg")
RNG = np.random.default_rng(4)


@pytest.fixture(autouse=True)
def same_pictures():
    global RNG
    RNG = np.random.default_rng(4)          # whatever ran before


def video(n=12, w=640, h=360):
    """Blocks that sit somewhere else in every frame, like a moving picture: no lasting edges."""
    out = []
    for _ in range(n):
        big = np.kron(RNG.integers(0, 256, (h // 40 + 2, w // 40 + 2)), np.ones((40, 40))).astype(np.uint8)
        dy, dx = RNG.integers(0, 40, 2)
        out.append(big[dy:dy + h, dx:dx + w])
    return np.array(out)


def screen(cam=(0.0, 0.0, 0.25, 0.3), n=12, w=640, h=360):
    """A changing video with a webcam box over it: borders stay, everything moves."""
    x, y, bw, bh = cam
    out = []
    for i, f in enumerate(video(n, w, h)):
        c = np.full((int(bh * h), int(bw * w)), 60 if i % 2 else 66, np.uint8)
        c += RNG.integers(0, 4, c.shape, dtype=np.uint8)
        f[int(y * h):int(y * h) + c.shape[0], int(x * w):int(x * w) + c.shape[1]] = c
        out.append(f)
    return np.array(out)


def moving(x0, x1, n=8, w=320, h=180):
    """Only the columns between x0 and x1 (fractions) change."""
    f = np.full((n, h, w), 90, np.uint8)
    f[:, :, int(x0 * w):int(x1 * w)] = RNG.integers(0, 256, (n, h, int(x1 * w) - int(x0 * w)), dtype=np.uint8)
    return f


CAM = FaceResult("box", box=(0.0, 0.0, 0.25, 0.3), face_cx=0.12, face=(0.09, 0.08, 0.06, 0.12))
FULLCAM = FaceResult("fullcam", face_cx=0.5, face=(0.45, 0.2, 0.1, 0.25), spread=0.14)


# ---- the webcam's real border ------------------------------------------------------

@pytest.mark.parametrize("cam", [(0.0, 0.0, 0.25, 0.3), (0.7, 0.6, 0.3, 0.4)])
def test_webcam_border_is_found_exactly(cam):
    face = (cam[0] + cam[2] * 0.4, cam[1] + cam[3] * 0.3, cam[2] * 0.25, cam[3] * 0.4)
    box, score = cam_box(screen(cam), face)
    assert score > 0.6
    assert np.allclose(box, cam, atol=0.012)


def test_poster_is_not_a_webcam():
    gray = np.repeat(screen(n=1), 12, axis=0)           # nothing moves
    faces = [[(0.1, 0.08, 0.06, 0.12)]] * 12
    assert classify_faces(faces, gray).kind != "box"


def test_unsure_means_the_whole_screen():
    noise = video()
    seen_half = [[(0.45, 0.3, 0.1, 0.25)] if i % 2 else [] for i in range(12)]
    face = classify_faces(seen_half, noise)
    assert face.kind == "none"                          # a scene change: the camera is there half the time
    assert plan_framing(moving(0.4, 0.6), face).layout == "GAMEPLAY_BLUR"


def test_only_the_final_cut_is_sampled(monkeypatch, tmp_path):
    from clipforge.render import facecam
    asked = []
    monkeypatch.setattr(facecam, "sample_frames", lambda v, a, b: asked.append((a, b)) or [])
    facecam.detect_facecam(tmp_path / "x.mp4", 12.0, 30.0)
    assert asked == [(12.0, 30.0)]


# ---- where the crop goes ------------------------------------------------------------

def test_crop_follows_the_action():
    right = plan_framing(moving(0.72, 0.95), CAM)
    left = plan_framing(moving(0.3, 0.45), CAM)
    assert right.layout == left.layout == "FACECAM_SPLIT"
    assert right.crop_x > 0.7 and left.crop_x < 0.5


def test_crop_always_holds_what_must_show():
    motion = np.zeros(100)
    motion[:20] = 1.0                                   # all the movement is on the left
    x, _ = crop_center(0.47, motion, (0.6, 0.9))
    assert x - 0.235 <= 0.6 and x + 0.235 >= 0.9


@pytest.mark.parametrize("face,wide", [(CAM, "FACECAM_FIT"), (FULLCAM, "GAMEPLAY_BLUR")])
def test_wider_than_the_crop_shows_the_whole_screen(face, wide):
    note = {"camera": "small" if face is CAM else "full", "need": [0.1, 0.9]}
    assert plan_framing(moving(0.4, 0.6), face, note=note).layout == wide


def test_bars_are_kept_when_that_makes_what_matters_fit():
    frames = moving(0.4, 0.8)
    frames[:, -14:] = 0                                 # a flat strip below the picture
    f = plan_framing(frames, CAM, note={"camera": "small", "need": [0.4, 0.85]})
    assert f.layout == "FACECAM_SPLIT" and f.content[3] == 1.0 and f.crop_x == pytest.approx(0.625, abs=0.02)


def test_captions_stay_off_hair_and_hats():
    low = FaceResult("fullcam", face_cx=0.5, face=(0.45, 0.45, 0.1, 0.25), spread=0.12, faces=[[(0.45, 0.45, 0.1, 0.25)]] * 12)
    f = plan_framing(moving(0.4, 0.6), low, note={"camera": "full", "alone": True, "need": None})
    tops = [q[1] for q in compose_mod.screen_faces(low, 1920, 1080, f)]
    assert min(tops) == pytest.approx((0.45 - 0.35 * 0.25) * 1920, abs=2)


def test_action_everywhere_without_a_note_shows_the_whole_screen():
    assert plan_framing(moving(0.0, 1.0), CAM).layout == "FACECAM_FIT"


def test_two_people_far_apart_are_both_shown():
    pair = [(0.1, 0.3, 0.09, 0.22), (0.75, 0.3, 0.09, 0.22)]
    face = classify_faces([pair] * 12, video())
    assert face.kind == "fullcam" and face.spread > 0.6
    assert plan_framing(moving(0.1, 0.9), face).layout == "GAMEPLAY_BLUR"


def test_one_person_fills_the_phone_and_stays_inside():
    f = plan_framing(moving(0.4, 0.6), FULLCAM, note={"camera": "full", "need": [0.4, 0.6]})
    assert f.layout == "FULLCAM"
    x, _, w, _ = output_box(FULLCAM.face, "FULLCAM", 1920, 1080, FULLCAM, f.content, f.crop_x)
    assert 0 <= x and x + w <= 1080


def test_ai_note_beats_the_judge_and_the_judge_is_the_fallback():
    note = {"camera": "small", "need": [0.6, 0.8]}
    assert plan_framing(moving(0.6, 0.8), CAM, note=note, editor="full").layout == "FACECAM_SPLIT"
    assert plan_framing(moving(0.6, 0.8), CAM, editor="full").layout == "FACECAM_FIT"
    mixed = {"camera": "full", "need": [0.6, 0.8]}      # it saw a full camera, the code saw a box
    assert plan_framing(moving(0.6, 0.8), CAM, note=mixed).layout == "GAMEPLAY_BLUR"


# ---- the AI's note ------------------------------------------------------------------

def test_note_keeps_only_usable_values():
    good = look.parse({"camera": "small", "matters": "x", "left": 10, "right": 17, "visual": True, "spoils": False})
    assert good["need"] == [0.5, 0.9] and good["visual"] and not good["spoils"]
    assert look.parse({"camera": "small", "left": 8, "right": 2})["need"] is None
    assert look.parse({"camera": "small", "left": "a", "right": 2})["need"] is None
    assert look.parse({"camera": "drone"}) is None
    assert look.parse({"camera": "full"})["spoils"] is True          # not said: be careful


def test_someone_alone_on_camera_fills_the_phone_even_when_his_arms_do_not_fit():
    note = {"camera": "full", "need": [0.3, 0.8], "alone": True}
    assert plan_framing(moving(0.4, 0.6), FULLCAM, note=note).layout == "FULLCAM"
    assert plan_framing(moving(0.4, 0.6), FULLCAM, note={**note, "alone": False}).layout == "GAMEPLAY_BLUR"


def test_scene_change_seen_by_the_ai_shows_the_whole_screen():
    note = {"camera": "mixed", "need": [0.6, 0.7]}
    assert plan_framing(moving(0.6, 0.7), CAM, note=note).layout == "GAMEPLAY_BLUR"
    assert plan_framing(moving(0.6, 0.7), FULLCAM, note=note).layout == "GAMEPLAY_BLUR"


def test_a_crop_that_cannot_work_is_not_rendered(monkeypatch, tmp_path):
    from clipforge.config import get_config
    huge = FaceResult("box", box=CAM.box, face=CAM.face, faces=[[CAM.face, (0.6, 0.0, 0.3, 1.0)]] * 12)     # fills the crop
    asked = []

    def render(*a, layout, out_path, **k):
        asked.append(layout)
        return SimpleNamespace(path=out_path, layout=layout)
    monkeypatch.setattr(compose_mod, "render_clip", render)
    monkeypatch.setattr(compose_mod, "check_file", lambda *a, **k: [])
    monkeypatch.setattr(compose_mod.ff, "gray_frames", lambda *a, **k: moving(0.6, 0.9))
    done = compose_mod.compose(tmp_path / "s.mp4", 0, 10, WORDS[:20], [Piece(0, 10)], get_config(), out_path=tmp_path / "o.mp4",
                               note={"camera": "small", "need": [0.6, 0.9]}, info={"width": 1920, "height": 1080}, face=huge)
    assert asked == ["FACECAM_FIT"] and "text over a face" in done.first_try


def test_note_failure_never_costs_the_clip(tmp_path, monkeypatch):
    cfg = SimpleNamespace(env={"DEEPSEEK_API_KEY": "x"})
    monkeypatch.setattr(look.ff, "grab_frames", lambda *a, **k: 1 / 0)
    assert asyncio.run(look.look(cfg, None, video=tmp_path / "v.mp4", start=0, end=10, payoff=5,
                                 what_happens="", said="", work=tmp_path)) is None


# ---- faces and text ------------------------------------------------------------------

@pytest.mark.parametrize("face", [(0.09, 0.03, 0.06, 0.12), (0.05, 0.1, 0.08, 0.15), (0.1, 0.16, 0.06, 0.12)])
def test_facecam_crop_stays_in_the_webcam_and_keeps_the_face(face):
    cw, ch, x, y = _facecam_crop(CAM.box, 1920, 1080, 1080, face)
    assert x >= 0 and y >= 0 and x + cw <= 0.25 * 1920 + 2 and y + ch <= 0.3 * 1080 + 2
    fx, fy, fw, fh = face_in_output("FACECAM_SPLIT", 1920, 1080, FaceResult("box", box=CAM.box, face=face))
    assert fx >= -1 and fx + fw <= 1081 and fy >= -1 and fy + fh <= TOP_H + 1


def test_face_sits_as_low_as_the_webcam_allows():
    top = lambda f: face_in_output("FACECAM_SPLIT", 1920, 1080, FaceResult("box", box=(0, 0, 0.44, 0.44), face=f))[1]
    assert top((0.18, 0.2, 0.06, 0.13)) >= 249           # room above him: clear of Instagram's bar


@pytest.mark.parametrize("layout", ["GAMEPLAY_BLUR", "FULLCAM", "FACECAM_SPLIT", "FACECAM_FIT"])
@pytest.mark.parametrize("busy", [[], [(300, 700)], [(500, 1150)], [(1150, 1400)], [(900, 1200)]])
def test_text_is_never_on_a_face(layout, busy):
    if layout.startswith("FACECAM"):
        busy = [b for b in busy if b[0] >= TOP_H]
    p = place_text(layout, busy)
    cap, under = (p.caption_y - CAP_HALF, p.caption_y + CAP_HALF), (p.caption_y_under_card - CAP_HALF, p.caption_y_under_card + CAP_HALF)
    card = (p.card_top, p.card_top + CARD_ROOM)
    for a, b in (cap, card, under):
        assert a >= (TOP_H if layout.startswith("FACECAM") else 250) and b <= 1570
        assert all(b <= x or a >= y for x, y in busy)
    assert under[0] >= card[1] or under[1] <= card[0]


# ---- the edit --------------------------------------------------------------------------

WORDS = [Word(w + ("." if i % 6 == 5 else ""), i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(["word"] * 60)]


@pytest.mark.parametrize("note,cold", [
    ({"visual": True, "spoils": False}, True), ({"visual": True, "spoils": True}, False),
    ({"visual": False, "spoils": False}, False), (None, False)])
def test_cold_open_only_for_a_visual_payoff_that_spoils_nothing(note, cold):
    assert process.good_cold_open(note) is cold
    plan = plan_edit(0, 28, WORDS, [], payoff_s=20.0, cold_open=process.good_cold_open(note))
    assert (plan[0].source == "cold") is cold


@pytest.mark.parametrize("style", STYLES)
def test_something_changes_every_five_seconds(style):
    plan = plan_edit(0, 28, WORDS, [], payoff_s=20.0, cold_open=False)
    out = add_beats(plan, WORDS, max_still=5.0, style=style)
    assert max(p.length for p in out) <= 5.01
    assert output_duration(out) == pytest.approx(output_duration(plan), abs=0.01)
    assert all(b.src_a == pytest.approx(a.src_b, abs=0.002) for a, b in zip(out, out[1:]))
    changed = [b.zoom != a.zoom for a, b in zip(out, out[1:])]
    assert all(changed) and min(p.length for p in out[:-1]) >= min(1.3, MIN_BEAT)


def test_beats_land_between_words_after_a_sentence():
    out = add_beats([Piece(0, 15)], WORDS, max_still=5.0)
    ends = [a.end for a in WORDS if a.w.endswith(".")]
    assert out[0].src_b == pytest.approx(ends[0] + 0.05, abs=0.01) or out[0].src_b == pytest.approx(ends[1] + 0.05, abs=0.01)


def test_clips_do_not_all_look_the_same_but_one_clip_does():
    assert len({pick_style(f"xqc{1798345000 + i * 7}") for i in range(12)}) == len(STYLES)
    assert pick_style("xqc1") == pick_style("xqc1")


@pytest.mark.parametrize("keep", [(0.1, 0.9), (0.0, 0.5), (0.6, 0.98), (0.0, 1.0), (0.4, 0.6)])
def test_zoom_never_pushes_what_matters_out(keep):
    z, still = compose_mod.safe_zoom(keep)
    assert z >= 1.0
    for v in keep:
        assert -1e-6 <= still + (v - still) * z <= 1 + 1e-6


# ---- the check --------------------------------------------------------------------------

def test_text_check_sees_each_fault():
    words = [Word("hello", 3.0, 3.5), Word("there", 3.5, 4.0)]
    make = lambda layout, **kw: build_ass(words, clip_start=0, clip_end=8, layout=layout, hook_text="A short hook", **kw)
    assert check.check_text(make("FULLCAM"), "FULLCAM", []) == []
    assert check.check_text(make("FULLCAM"), "FULLCAM", [(400, 1200, 200, 200)]) == ["text over a face"]
    assert "text outside the safe area" in check.check_text(make("FULLCAM", place=TextPlace(1700, 270, 1700)), "FULLCAM", [])
    assert "text over the facecam" in check.check_text(make("FACECAM_FIT", place=TextPlace(760, 600, 920)), "FACECAM_FIT", [])
    early = [Word("hello", 0.5, 1.0)]
    both = build_ass(early, clip_start=0, clip_end=8, layout="FULLCAM", hook_text="A hook", place=TextPlace(330, 270, 330))
    assert "two texts over each other" in check.check_text(both, "FULLCAM", [])


def test_cropped_off_is_noticed():
    assert check.check_need((100, 0, 800, 1920)) == [] and check.check_need(None) == []
    assert check.check_need((-80, 0, 800, 1920)) and check.check_need((500, 0, 700, 1920))


def make(path, video, audio, seconds=8, size="1080x1920"):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"{video}{':' if '=' in video else '='}s={size}:r=30:d={seconds}",
                    "-f", "lavfi", "-i", audio, "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    return path


@needs_ffmpeg
def test_frozen_and_silent_files_are_caught(tmp_path):
    src = make(tmp_path / "src.mp4", "testsrc2", "sine=440", size="640x360")
    look_at = lambda f: check.check_file(f, src, 0, 8, expected=8, layout="GAMEPLAY_BLUR", face=FaceResult("none"))
    assert look_at(make(tmp_path / "ok.mp4", "testsrc2", "sine=440")) == []
    assert look_at(make(tmp_path / "frozen.mp4", "smptebars", "sine=440")) == ["the picture freezes"]
    assert look_at(make(tmp_path / "silent.mp4", "testsrc2", "anullsrc")) == ["no sound"]
    assert "the picture is black" in look_at(make(tmp_path / "black.mp4", "color=c=black", "sine=440"))
    # A source that stands still itself is not the render's fault.
    still = make(tmp_path / "still.mp4", "smptebars", "sine=440", size="640x360")
    assert check.check_file(tmp_path / "frozen.mp4", still, 0, 8, expected=8, layout="GAMEPLAY_BLUR", face=FaceResult("none")) == []


@pytest.mark.parametrize("wrong,layouts,left", [
    ([["the picture freezes"], []], ["FACECAM_SPLIT", "FACECAM_FIT"], []),
    ([["no sound"], ["no sound"]], ["FACECAM_SPLIT", "FACECAM_FIT"], ["no sound"]),
    ([[]], ["FACECAM_SPLIT"], [])])
def test_failed_check_falls_back_to_the_whole_screen_then_tells(monkeypatch, tmp_path, wrong, layouts, left):
    tried = []

    def once(*a):
        framing = a[-2]
        tried.append(framing.layout)
        return compose_mod.Composed(None, framing, [], list(wrong[len(tried) - 1]))
    monkeypatch.setattr(compose_mod, "_once", once)
    monkeypatch.setattr(compose_mod.ff, "gray_frames", lambda *a, **k: moving(0.7, 0.9))
    done = compose_mod.compose(tmp_path / "s.mp4", 0, 10, [], [Piece(0, 10)], None, out_path=tmp_path / "o.mp4",
                               info={"width": 1920, "height": 1080}, face=CAM)
    assert tried == layouts and done.problems == left


@needs_ffmpeg
def test_whole_path_renders_and_passes(tmp_path):
    from clipforge.config import get_config
    src = make(tmp_path / "src.mp4", "testsrc2", "sine=440", seconds=12, size="1280x720")
    done = compose_mod.compose(src, 1, 11, WORDS[2:22], plan_edit(1, 11, WORDS[2:22], [], 6.0, cold_open=False), get_config(),
                               out_path=tmp_path / "clip.mp4", hook="Look at this one", seed="a")
    assert done.problems == [] and done.framing.layout == "GAMEPLAY_BLUR"
    assert len(done.plan) > 2 and max(p.zoom for p in done.plan) <= compose_mod.UNSURE_ZOOM
    json.dumps(done.framing.to_dict())
