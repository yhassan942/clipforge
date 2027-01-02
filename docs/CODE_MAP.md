# Code map

Where everything is, and where to look when something breaks. Each folder's `__init__.py` says what its files do, each file
starts with what it is for, and each function says what it does.

## The path of one clip

```
watch/ -> capture/ -> detect/ -> pipeline/ -> render/ -> review/ -> posting/
who is     record the   did some-   is it       make the    you        upload
live?      stream       thing       good? (AI)  video       decide     it
                        happen?
```

`supervisor.py` starts all of it and hands each moment from one step to the next.

## Folders

| Folder | Job | Open this first |
| --- | --- | --- |
| `clipforge/watch/` | Who is live | `live.py` |
| `clipforge/capture/` | Record video, read chat, listen to speech | `session.py` |
| `clipforge/detect/` | Notice that something happened. Free, no AI | `gate.py` |
| `clipforge/pipeline/` | From a moment to a finished clip: words, AI judge, title | `process.py` |
| `clipforge/render/` | Make the vertical video: layout, cuts, captions, final check | `compose.py` |
| `clipforge/review/` | Discord bot and dashboard, where you decide | `discord_bot.py` |
| `clipforge/posting/` | The posting queue, YouTube and Instagram | `queue.py` |
| `clipforge/old_videos/` | Clips from a VOD or a file | `replay.py` |
| `clipforge/measure/` | Labels, tests on real moments, statistics | `evaluate.py` |
| `clipforge/prompts/` | What the AI is told, as plain text | `judge_system.txt` |
| `clipforge/models/` | The face finder | |
| `clipforge/util/` | ffmpeg, logging, trying again | `ffmpeg.py` |

Loose files in `clipforge/`, because every folder uses them:

| File | Job |
| --- | --- |
| `cli.py` | Every `clipforge ...` command |
| `supervisor.py` | The running app, and the Discord commands |
| `config.py` | Reads `config/` and `.env`. The defaults are here |
| `db.py` | The database, with a list of its tables |
| `health.py` | The account checks of `clipforge doctor` |

## Something broke. Where do I look?

1. Run `clipforge doctor`.
2. Open `data/logs/clipforge.log`. The third column is the file: `posting.queue` is `clipforge/posting/queue.py`.
3. Find it here:

| What you see | Look in | Function |
| --- | --- | --- |
| A streamer is live but not watched | `watch/live.py` | `priority_live`, `pick_slots` |
| Recording stops or restarts a lot | `capture/recorder.py` | `start`, `restart` |
| No chat | `capture/chat.py` | `twitch_chat`, `kick_chat` |
| Something happened, but no clip | `clipforge stats` first, then `detect/gate.py` | `evidence` |
| Too many or too few clips | `config/settings.yaml` (`rank.min_score_to_render`), then `pipeline/rank.py` | `score_of` |
| The AI does not answer, or costs too much | `pipeline/rank.py` | `_complete` |
| The AI judges strangely | `prompts/judge_system.txt`, `pipeline/taste.py` | |
| A clip starts or ends at a bad place | `pipeline/window.py` | |
| Wrong words or names in captions | `config/glossary.yaml`, `pipeline/names.py` | `fix_names` |
| Bad title, hook or hashtags | `pipeline/package.py`, `prompts/package_system.txt` | `write` |
| Wrong layout or crop | `render/framing.py`, `render/facecam.py` | `plan_framing`, `classify_faces` |
| Text too wide or in the wrong place | `render/textfit.py`, `render/captions.py` | `fit`, `place_text` |
| Bad cuts or zooms | `render/edit.py` | `plan_edit` |
| ffmpeg fails | `render/render.py` | `render_clip` |
| Discord buttons or messages | `review/discord_bot.py` | `ClipView`, `ApprovalBot` |
| A `!command` in Discord | `supervisor.py` | `handle_command` |
| The dashboard | `review/dashboard.py` | `create_app` |
| An approved clip did not upload | `clipforge upload` first, then `posting/queue.py` | `run_one`, `_failed` |
| YouTube says no | `posting/youtube.py` | `_error`, `upload` |
| Instagram says no | `posting/instagram.py` | `upload` |
| A setting does nothing | `config.py` | `Settings`, `apply_profile` |
| The disk fills up | `supervisor.py` | `cleanup_disk` |

## Tests

| To check a change in | Run |
| --- | --- |
| `detect/` | `pytest tests/test_core.py tests/test_gate.py tests/test_evidence_and_edit.py` |
| The AI judge, and learning from you | `pytest tests/test_judge.py tests/test_taste.py` |
| Captions, names, text size | `pytest tests/test_captions.py tests/test_held_moments_and_text_fit.py` |
| Layout and crop | `pytest tests/test_framing.py` |
| Titles and hashtags | `pytest tests/test_post_text.py` |
| `posting/` | `pytest tests/test_posting.py tests/test_posting_states.py` |
| Discord, dashboard, joined videos | `pytest tests/test_delivery_and_dashboard.py` |
| `old_videos/` | `pytest tests/test_popular.py tests/test_replay_end_to_end.py` |
| `measure/`, restarts | `pytest tests/test_replay_labels_eval.py tests/test_restart_and_stats.py` |
| `health.py` | `pytest tests/test_health.py` |
| The whole app on a local test stream | `pytest tests/test_live_end_to_end.py` |

## Other folders

| Folder | What is in it |
| --- | --- |
| `config/` | Every setting, with a comment for each. Also the login files, which Git never sees |
| `docs/` | This map, [INSTALL](INSTALL.md), [ARCHITECTURE](ARCHITECTURE.md) and [REPO_IDEAS](REPO_IDEAS.md) |
| `docs/history/` | The plan, the audit and the change list. They use the file names of their time |
| `scripts/` | Start ClipForge together with Windows |
| `data/` | Everything ClipForge makes. Not in Git |

Inside `data/`: `clipforge.db` is the database, `clips` the finished videos, `outbox` the files for posting by hand, `snapshots`
and `buffers` raw footage that is cleaned up by itself, `vods` downloaded videos, `testset` the labeled moments, `taste.json` what it
learned from you, and `logs` the log.
