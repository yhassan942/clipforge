# What changed on 2026-12-27, and why

Everything is on the `quality-upgrade` branch, not pushed. The findings behind it are in [AUDIT.md](AUDIT.md).

## Posting

| Change | Why | Tradeoff |
| --- | --- | --- |
| New state **unconfirmed**: the upload was sent, the answer got lost | It used to be "failed", and trying a failed post again could put the same clip online twice | You sometimes have to look at the account and press "It is up" or "Not there, post again" |
| New state **processing**: after an upload, YouTube is asked once a minute whether it accepted the video | A finished upload can still be refused, and nothing noticed | Needs one more permission, so you must log in again |
| Only one live post per clip and platform, enforced by the database | A rule in the database holds even if the code has a bug | None |
| **Auto-posts only:** at most 6 a day per platform, an hour apart | The brief asks for it. You had such a limit removed on 2026-12-26, so it does not touch clips you approve yourself. 0 turns it off | A very good day may leave clips waiting |

Auto-post itself is still **off**.

## Clip quality

| Change | Why | Tradeoff |
| --- | --- | --- |
| A waiting moment is saved, and goes on after a restart | 39 of 183 moments that passed the evidence check were lost when the app stopped. The cheapest way to get more good clips | Moments over 4 hours old are dropped and counted |
| Footage of clips you decide is kept (`data/testset/decided`) | It used to be deleted after a day, so your real taste could never be replayed | Some disk space |
| `clipforge eval --split mine` replays those clips | Measures a change against what you really chose, not against general labels | Only 6 clips so far |
| `clipforge stats` | Shows how often you approve, by score, kind, signals and streamer, with the range each number could really be in | None |
| `rank.skip_kinds`, empty | Lets you drop a kind of clip, for example "other" | Off, because the data does not prove it helps |

**I did not tune anything, because the data cannot support it.** Before and after are the same: tuning set 9 of 11 passed clips
good, 9 of 18 good ones found; held-back set 0 of 8. Your own decisions: approved clips score above rejected ones 57% of the time,
and a coin gives 50%. With 8 approvals, almost any threshold I picked would be fitted to luck.

## Old videos

| Change | Why | Tradeoff |
| --- | --- | --- |
| `replay URL --from --to` | Downloads only that part, not the whole VOD (yt-dlp's `--download-sections`) | Starts at the nearest key frame, so a few seconds off |
| `replay URL --popular N` | Goes to the moments viewers replayed (YouTube) or clipped (Twitch) most | Views are not your taste: the AI still judges each one, and they are kept out of the live numbers |

## Seeing what is going on

- **`clipforge doctor`** now tries every login instead of only looking for a key, and lists posts that wait for you. The YouTube
  warning comes two days before the weekly login ends.
- **Dashboard:** posts that need you come first, and there is a clip quality section.
- **Docs:** README, INSTALL, ARCHITECTURE and the status file match the code. The status file claimed 679 tests; it was 571.

## Tried or considered, and left out

- **Cropping to the speaker:** built a prototype and ran it on real footage. It followed a face in a drawing and picked silent people.
  Only 6 of 142 moments need it, and the whole screen is always safe.
- **Recording from the start of a stream** (`live_from_start`): works where the channel saves VODs, but `replay` on the VOD does the same later.
- **ClipsAI's topic splitting:** finds topics, not punchlines, and needs another model next to Whisper on 8 GB.
- **Running Postiz:** 8 services beside the recorder. I used its ideas (separate states, reading apart from writing) and none of its code.

## What was tested

| What | How | Result |
| --- | --- | --- |
| All tests | 5 parallel parts, 2 min 13 s | 620 passed (571 before) |
| YouTube upload | Real, private, killed twice: once halfway, once after YouTube had answered | One video, no copy |
| The whole app | Real live streams, posting and Discord off, killed hard while a moment waited | 11 minutes on 2 streams, 55 possible moments, 8 finished clips, $0.05. The waiting moment was judged after the restart |
| Popular moments | Real Twitch VOD, 4 minutes downloaded (176 MB) | Found and judged. The AI turned it down |
| Dashboard | Opened in a browser on a copy of your database | Works |

## Not tested, and how you can

| What | How |
| --- | --- |
| YouTube's processing check | Run `clipforge youtube-connect`, approve one clip while uploads are private, and watch it go from "processing" to "posted" |
| Instagram | Needs your professional account, Facebook Page and Meta app (INSTALL.md). There is no private option, so the first post is public |
| `!posts confirm` and `!posts repost` in Discord | Only tested with a fake Discord. They need a post that really is unconfirmed |
| Auto-post limits | Tested with a fake clock only. They matter once auto-post is on |

## If someone asks how it avoids posting twice

The last step of an upload is the only dangerous one. Before it, the app writes "last step sent" to the database. If it crashes
after that, it does not repeat the step: it asks the platform what it has. If the platform cannot say, a person decides. So a
crash can cost a delay, never a second post.
