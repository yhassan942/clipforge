# Audit, 2026-12-27

File names are from before the code was sorted into folders. [The code map](../CODE_MAP.md) has today's.

What ClipForge really does today, checked against the brief. "Public" is commit `bd370ca` on GitHub, which the brief was
written from. "Local" is the `quality-upgrade` branch, 23 commits later. All 571 tests passed at the start.

## One clip, from detection to delivery (local)

1. `session.py` `_segments_loop`: a 10 s segment closes; loudness, motion and words are measured.
2. `gate.py` `tick`: one hype value per second. A peak opens a candidate.
3. `gate.py` `evidence`, 25 s later: two of three groups must agree (streamer, audience, screen). Saved in `candidates`, passed or not.
4. `session.py` `_handle_trigger`: 57 s snapshot, then `supervisor.submit` puts the job in a queue **held in memory**.
5. `process.py` `judge_moment`: Whisper, frames, a short AI triage, then a judge that must quote its proof. The score is computed in code.
6. `process.py` `_render_moment`: framing, captions, words for each platform, one ffmpeg render, automatic checks.
7. `approve.py` `post_clip`: Discord. An Approve writes the decision and its posts in one database step (`posting.py` `approve`).
8. `posting.py` `run_one`: one post at a time per platform, through `youtube.py` or `instagram.py`.

## The brief's notes, checked

| Note | Public | Local now |
| --- | --- | --- |
| Failed uploads are recorded and never retried | True (`supervisor.py:90-95`) | Fixed: 4 tries with growing waits, resumed after a restart |
| YouTube is untested | True (`youtube.py:3`) | One real private upload is done. The file's own header was out of date |
| Unaudited projects are locked to private | Was true | **No longer true.** Google dropped it on 2026-11-02 (YouTube API revision history) |
| No score-based auto-post, approvals expire after 45 min | True | Fixed: auto-post exists and is off; approvals stay open 12 hours |
| Skipped moments are only logged | True (`process.py:199`) | Fixed: every candidate is a row with signals, score and reason |
| Taste is the latest 6 + 6 descriptions | True (`process.py:88`) | Extended: same-type examples, checked rules, counted tags (`taste.py`) |
| Any 2 signals pass | True (`session.py:341`) | Now 2 different groups. Loudness plus motion still passes, see below |
| yt-dlp downloads whole VODs | True (`cli.py:162`) | Still true |
| ClipsAI: last commit January 2024, heavy, over 8 sentences, 15 s minimum | True (`clipfinder.py:33`, `:210`; `setup.py`) | - |
| Postiz: Postgres, Redis, Temporal, Elasticsearch | True (`docker-compose.yaml`: 8 services, 2 of them Postgres) | - |
| Postiz gives Meta a public `video_url` | True (`instagram.provider.ts:906`) | Not needed: Meta takes the file directly (below) |

Also wrong in our own docs: the status file said 679 tests pass. The real number was 571.

## What the database says

37 clips decided, 8 approved. Only 22 of those were made after the AI could see the picture (8 approved, 36%).

- **The score does not predict your taste yet.** Approved clips average 65.5, rejected 62.7. Picking one of each at random, the
  approved one has the higher score 59% of the time; a coin gives 50%. By band: 50s 4 of 9, 60s 0 of 5, 70s 4 of 8.
- **Loudness plus motion is not the cause of boring clips.** Those clips are approved 5 of 12 times, the others 3 of 9.
  It is also 7 good and 7 bad in the labeled set. Dropping it would cost most of the good clips.
- **Chat plus motion** looks weak: 0 of 4 approved. That can still be chance (p = 0.13).
- **Type "other"** (not funny, rage, drama or skill) looks weak: 1 good and 7 bad among everything kept. Also possibly chance (p = 0.11).
- **What it learned from your taps has not helped measurably:** 6 of 16 approved before, 2 of 6 after. Too few to tell.
- Reject reasons: only 7 of 29 rejections have one. "Boring" 3, "needs context" 2, layout 1, other 1.
- **Labeled set:** tuning 9 of 11 passed were good, 9 of 18 good ones kept. Held back: 0 of 8 passed were good. 64 held-back moments
  are not labeled, and only 2 of the 25 labeled ones are good, so that set cannot measure improvement.
- **39 of 183 moments that passed the gate were lost** because the app stopped while they waited in memory.
- The footage of a decided clip is deleted after a day, so your real decisions cannot be replayed.

## Platform rules (official docs, read 2026-12-27)

- **YouTube:** 100 uploads a day per project, in their own quota. No audit needed below that. Login expires every 7 days while the
  Google app is in Testing. Reading whether a video finished processing needs the extra `youtube.readonly` permission.
- **Instagram:** a professional account linked to a Facebook Page, with a Meta app using Facebook Login for Business. Direct file upload
  works (`upload_type=resumable`), so no public hosting is needed. 50 or 100 posts per 24 hours (Meta's pages disagree). No private option.

**Only you can do:** log in to YouTube again (weekly while in Testing); publish the Google app, which needs a home page and privacy policy;
create the Instagram account, Page and Meta app; label moments; approve and reject.

## Ideas

| Idea | Source | Changes | Decision | Why | Effort |
| --- | --- | --- | --- | --- | --- |
| "Unconfirmed" as its own state, never retried by itself | Postiz `post.workflow.v1.1.3.ts:313` | `posting.py`, `db.py` | Adapt | Today it is a "failed" post, and `!posts retry` can post it twice | S |
| Separate read-only status check after the upload | Postiz `:60`, `youtube.provider.ts:642` | `youtube.py`, `posting.py` | Adapt | A finished upload can still be refused by YouTube | M |
| Retry reads freely, never retry a publish | Postiz `:83` | - | Already there | `last_part` is saved before the final step | - |
| Refresh expired tokens | Postiz | - | Already there | `youtube.py` `_access_token` | - |
| Run Postiz itself | Postiz | - | Skip | 8 services beside recording, and it needs public video links for Instagram | L |
| Daily cap and spacing for auto-posts | Brief | `posting.py` | Build | Only for posts made without you; what you approve still goes out at once | S |
| Keep the moment queue on disk | Audit | `supervisor.py`, `db.py` | Build | 39 of 183 good-enough moments were lost | M |
| Keep footage of decided clips and replay them | Audit | `testset.py`, `evaluate.py` | Build | The only way to test changes on your real taste | M |
| Quality and failure numbers in one place | Brief | `stats.py`, `dashboard.py` | Build | You cannot tune what you cannot see | M |
| Drop type "other", or chat plus motion | Audit | `rank.py` | Flag, off | Not proven on held-back data | S |
| Download only part of a VOD | yt-dlp `download_ranges` | `cli.py` | Adopt | Minutes instead of hours for one moment | S |
| Most replayed parts of a video | yt-dlp `heatmap` | `popular.py` | Adopt | Finds moments in old videos. Views are not your taste, so kept apart | M |
| Most viewed Twitch clips in a VOD | Twitch API, yt-dlp | `popular.py` | Adopt | Same | S |
| Recover missed footage with `live_from_start` | yt-dlp | - | Skip for now | Tested on 4 live channels: worked on the 3 that save VODs. `replay --from --to` on the VOD does the same job later, without taking a live slot | S |
| TextTiling on long talk | ClipsAI | - | Skip | Finds topics, not payoffs. Needs a new model beside Whisper on 8 GB | L |
| Crop to whoever is speaking | ClipsAI `resizer.py:822` | `render/` | Tried, not adopted | See below | M |
| Install ClipsAI | ClipsAI | - | Skip | Unmaintained; torch, pyannote, mediapipe and facenet | - |

## Cropping to the speaker: the test

Idea: the speaker is the face whose mouth moves most beyond the head's own movement. Tried with the YuNet detector already in the
project, at 10 frames a second, on every saved moment with a full-screen camera and two or more people: 6 of 142 moments.

- In 2 of the 6, no face was found often enough to follow.
- In one, a face in a drawing was followed as a person. In another, a man with a covered mouth "spoke" for 2 of 10 windows.
- In one, the woman is visibly singing, and the silent man beside her won 5 of 10 windows. That footage has no sound to check against.
- Mouth movement rose with the voice in one clip only (correlation 0.43 and 0.23; the others -0.08 to 0.24).

A wrong crop hides the person who is talking; the whole screen never does. With 4 in 100 moments affected, it is not worth a
heavier speaker model on 8 GB next to Whisper.
