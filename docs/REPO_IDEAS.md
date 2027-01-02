# What came from the three repos

You gave me yt-dlp, ClipsAI and Postiz to take ideas from. This lists everything that was added because of them, where it
is, and what was left out. **No code was copied from any of them**, so no license notice is needed.

## yt-dlp (Unlicense): the program is used, as a tool

| Added | Where | How to use it |
| --- | --- | --- |
| Download only part of a video, not the whole VOD | `old_videos/popular.py`, `download` | `clipforge replay URL --from 1:02:00 --to 1:10:00` |
| Find the parts viewers replayed most (YouTube's replay graph) | `old_videos/popular.py`, `heat_peaks` | `clipforge replay URL --popular 5` |
| The same for Twitch, from the clips viewers made | `old_videos/popular.py`, `clip_peaks` (Twitch's own API) | the same command |

Checking whether a YouTube channel is live (`watch/platforms.py`) already used yt-dlp before the upgrade.

**Left out:** recording a stream from its beginning (`live_from_start`). It worked on 3 of 4 live channels, the ones that save
VODs, and `replay` on the VOD gives the same footage later.

## Postiz (AGPL-3.0): design ideas only

Copying its code would force this project to become AGPL too, so I read it for ideas and wrote my own.

| Added | Where | Why |
| --- | --- | --- |
| State "unconfirmed": sent, but the answer got lost | `posting/queue.py`, `_failed` and `settle` | Trying such a post again could put a clip online twice |
| State "processing": ask after the upload whether the video was accepted | `posting/queue.py`, `check_one`; `posting/youtube.py`, `check` | YouTube can still refuse a finished upload |
| Questions may be repeated, sending may not | `posting/queue.py`, `check_one` apart from `run_one` | Asking twice is harmless, posting twice is not |

Trying again after an error and renewing logins were in ClipForge already.

**Left out:** running Postiz itself. It needs 8 services beside the recorder, and a public web address for Instagram videos.

## ClipsAI (MIT): tried, nothing kept

| Idea | What happened |
| --- | --- |
| Crop to the person who is speaking | I built a test version on ClipForge's own face finder. It followed a face in a drawing and picked silent people. Only 6 of 142 moments would need it |
| Split a talk into topics | Not built. It finds where a topic changes, not where the joke lands, and needs a second AI model next to Whisper on 8 GB |
| Installing it | No. Last updated January 2024, and it brings torch, pyannote, mediapipe and facenet |

The measurements are in [history/AUDIT.md](history/AUDIT.md).

## Added from your brief and the audit, not from a repo

| Added | Where |
| --- | --- |
| Waiting moments survive a restart | `supervisor.py`, `resume` |
| Footage of clips you judged is kept and can be replayed | `measure/testset.py`, `measure/evaluate.py` (`clipforge eval --split mine`) |
| How often you approve clips, with how sure the number is | `measure/stats.py` (`clipforge stats`, dashboard) |
| Limits for posts made without you | `posting/queue.py`, `auto_wait` |
| The database refuses a second live post of the same clip | `db.py`, index `one_live_post` |
| Every login is really tried | `health.py` (`clipforge doctor`) |
| Text is measured in the font that is drawn | `render/textfit.py` |
| Clips approved before an account was connected can be sent | `cli.py`, `upload`; `posting/queue.py`, `missed` |
