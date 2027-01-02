# Architecture

This document explains how ClipForge is put together and why it is built the way it is. The README gives an overview. This goes one level deeper: the concurrency model, a moment's lifecycle, the data model, and how each failure is contained.

## Concurrency model

ClipForge is a single Python process built on `asyncio`. Blocking work (ffmpeg, whisper, OpenCV, file I/O) runs in a thread pool of 48 threads, so the event loop only coordinates and never computes.

```mermaid
flowchart TB
    subgraph Loop["asyncio event loop"]
        SUP[Supervisor]
        WAT[Live watcher<br/>every 20 s]
        subgraph S1["Session × N (one per live stream)"]
            SEG[segments loop]
            CHAT[chat loop]
            DET[detect loop, 1 Hz]
            VC[viewer-clips loop, 30 s]
        end
        Q[(priority job queue)]
        WK[clip workers × K]
        BOT[Discord bot]
        WEB[FastAPI dashboard]
    end
    subgraph Threads["thread pool (48)"]
        FF[ffmpeg / ffprobe]
        WH[whisper<br/>GPU semaphore]
        CV[OpenCV]
    end
    REC[[streamlink | ffmpeg<br/>child processes]]

    WAT --> SUP --> S1
    REC --> SEG
    DET -- candidate passes evidence --> Q --> WK
    SEG & WK --> Threads
    WK --> BOT
```

- **The supervisor** starts and stops sessions as streams go live or offline. Each session is a set of tasks, and one failing never touches the others.
- **Recording** happens in child processes (`streamlink` piped into ffmpeg), so a stuck stream can be killed and restarted without touching Python state.
- **The job queue** is ordered by watchlist priority, then hype. `K` workers (sized to the GPU's NVENC sessions) pull from it. Each job has a timeout, and a job older than its age limit is dropped and counted. A waiting job is also saved in its `candidates` row, so after a restart it goes on if it is under `pipeline.resume_minutes` old.
- **The GPU** is guarded by a semaphore sized from the hardware profile. Clip transcriptions mark themselves as waiting before they acquire it. The live transcriber holds back while any are waiting, so live listening can never delay a clip.
- **Logging** goes through a `QueueHandler`, with a listener thread doing the writes. On Windows, selecting text in the console blocks writes to it; without the queue, that blocked the whole event loop for minutes.

## Lifecycle of a moment

| t (s) | Where | What happens |
| --- | --- | --- |
| 0 | the stream | Something happens |
| 0–10 | recorder | The 10 s segment containing it closes and gets wall-clock timestamps |
| ~14 | segments loop | Loudness per second, keyframe motion per second, segment queued for live transcription |
| ~14 | detect loop | Runs about 14 s behind real time, so every second has all of its signals. Hype crosses the threshold, then peaks |
| +6 | detector | Settles and emits a trigger at the peak |
| ~25 | session | Waits for reactions, then checks the evidence: viewer clips, speech cues, voice, chat reactions, motion |
| ~26 | session | Takes a snapshot: 45 s before the peak to 12 s after, built from ring-buffer segments without re-encoding |
| +5–10 | worker | Transcribes the snapshot (word timestamps); picks a word-aligned first cut; quality flags |
| +1 | worker | Grabs 8 JPEG stills |
| +5–15 | worker | AI triage, then a judge for survivors (nine frames around the payoff). Code checks the proof and the cut, and computes the score |
| +3–5 | worker | AI note on what must stay visible; quiet intervals → edit plan; webcam border and crop position → layout |
| +10–25 | worker | One ffmpeg render (NVENC), then a 720p preview |
| +4 | worker | Checks the finished clip; one more render as the whole screen if a crop failed |
| ~60–90 | bot | Posted to Discord with the evidence, the summary, a preview and buttons |

An **Approve** sends the file and caption to the owner and puts the clip in the posting queue for each connected platform. A **Reject** asks for a reason and offers a text box for the owner's own words, which trigger a new round of learning. Both are stored and shown to the editor on future decisions.

## Signals in detail

**Chat.** Messages are filtered (known bots, `!commands`, sub/raid/gift notices) and normalized. Laughing or shocked reactions (emotes such as `KEKW`, `LMAO`, `W`, `NO WAY`, 💀; weighted list in `config/hype_tokens.yaml`, repeated letters collapsed) are counted separately from ordinary messages. Short ambiguous tokens only count in short messages. The chat value per second combines the message count with the summed token weights. The evidence gate also uses the share of reactions in a 6-second window.

**Audio.** RMS loudness per second, from the decoded segment.

**Motion.** Mean absolute difference between consecutive keyframes at 160×90, mapped onto the seconds their timestamps fall in. Only keyframes are decoded (`-skip_frame nokey`).

**Fusion.** Each signal becomes a robust z-score against the last 300 s of the same stream: `(x − median) / max(1.4826·MAD, floor)`, capped. Hype is a weighted sum (chat 0.5, audio 0.3, motion 0.2 by default). Once a stream has five minutes of history, its threshold calibrates itself: the quantile of its own hype that allows about `max_triggers_per_hour` × 8 s above the line, never below the default.

## Data model

All state lives in one SQLite file (`data/clipforge.db`) in WAL mode, so the dashboard reads while workers write. Columns added after the first release are migrated in place at startup.

| Table | Holds |
| --- | --- |
| `sessions` | Each watched stream: platform, handle, category, buffer folder, start and end |
| `moments` | Every detector trigger: peak time, hype, signal components, outcome (rendered, discarded, expired) |
| `clips` | Everything about a clip: cut, layout, transcript, score, editor summary, packaging, edit plan, content box, evidence, approval state, reject reason, timings |
| `candidates` | Every possible moment, kept or not: signals, evidence, the step that dropped it, the AI's score, and the job itself while it waits |
| `posts` | The posting queue: one row per clip and platform, with its status, tries, next try, resume state and result |
| `switches` | Settings changed while running: post mode, posting paused, whether auto-posts may be public |
| `events` | Warnings and errors (dropped, failed and timed-out jobs), for diagnosis |
| `llm_usage` | Tokens and cost per day, which enforces the cost cap |

A post is `queued`, `uploading`, `processing` (sent, the platform is still checking it), `posted`, `failed` (certainly not online), `unconfirmed` (may be online), `needs_login` or `cancelled`. Only `failed` can be tried again with one tap; `unconfirmed` first asks whether the owner looked.

Clip files live under `data/clips/<handle>_<timestamp>/`. A cleanup loop deletes ended-session buffers after 2 hours, snapshots after 24 hours and clips after 14 days. If the data folder is still over `storage.max_total_gb`, it deletes the oldest snapshots and clips until it is under 90% of the cap.

## Failure handling

| Failure | Containment |
| --- | --- |
| Stream goes offline or stalls | Stall detected from segment-file freshness; recorder restarted with backoff; session ends when the platform reports offline |
| Machine sleeps or the event loop stalls | The detect loop jumps over the gap instead of replaying it, so stale data cannot cause a burst of false triggers |
| Chat disconnects | Reconnect with backoff; the session keeps running on audio, motion and speech |
| Platform API errors | Retry with exponential backoff; one platform failing never blocks the others |
| LLM fails on images | Retried once with frames, then the moment is held; later calls still send frames |
| LLM down, bad JSON or over budget | The moment is held and retried every minute until stale (15 min), with one Discord alert; nothing renders |
| GPU libraries missing | Whisper falls back to the CPU; live listening turns itself off; NVENC falls back to libx264 |
| Render fails, or produces no video | GPU decode + fast seek → CPU decode → exact seek |
| A job hangs | `asyncio.wait_for` timeout, then counted and logged |
| Backlog | Jobs past `max_job_age_minutes` are dropped and counted; the live transcriber sheds old segments |
| Two trims pressed quickly | A per-clip lock serializes re-renders; writes are atomic file swaps |
| Disk fills | Size-capped cleanup and a free-space alert; clips still waiting to be posted are kept |
| Restart in the middle of an upload | YouTube: the session address is saved before any video is sent, and YouTube is asked what it already has. Instagram: the container is saved, and its status is checked before publishing |
| Upload finished, answer lost | The platform is asked before anything is sent again. If it cannot say, the post becomes `unconfirmed` and only the owner may send it again |
| The platform refuses a video after the upload | YouTube is asked once a minute for up to 2 hours, read-only. Needs the read permission |
| The app stops while moments wait | They are saved with their footage and go on after the restart; too old ones are marked `lost`, so the loss is counted |
| Platform login expired | All its posts are held, one Discord message says which command to run, and they continue after it |
| Upload fails | Four tries with growing waits, each reported in Discord, then handed back |
| A platform's own daily limit is reached | All its posts wait 6 hours and try again, without using up a try |
| Double tap on Approve | The approval and its posts are one conditional database write, and a unique index allows one live post per clip and platform |
| Discord is down | Posting goes on; messages are kept and sent when it is back |

## Design decisions and trade-offs

- **Local-first, not cloud.** Recording many 1080p60 streams and rendering with NVENC is cheap on a desktop GPU and expensive in the cloud. The only remote call per clip is one LLM request.
- **Wait 25 seconds before deciding.** Waiting costs freshness, but most of the useful evidence (viewer clips, the streamer's reaction, chat catching up) arrives after the peak. Clips posted a little later but good beat clips posted instantly but dull.
- **Live and replay share one gate.** `gate.py` never reads the clock; live passes real time and `replay.py` passes the footage's own time, handing over each segment and viewer clip only when a live session would have had it. Every candidate, including dropped ones, is a row in the `candidates` table with its signals, evidence, the step that dropped it, the AI's ratings and the cost.
- **Changes are measured, not guessed.** `clipforge label` collects good/bad labels without showing the AI's opinion, and `clipforge eval` replays the same footage and reports precision, recall and cost. Replies are cached by model, prompt and images, so a repeat run is free. Whole channels are held back from tuning.
- **The LLM edits; it never detects.** Calling a model every second on every stream is slow and expensive. Cheap statistics find candidates, the evidence gate filters them, and the model judges only the few that are left.
- **One ffmpeg graph per clip.** Rendering the pieces separately and concatenating them would re-encode twice and drift A/V sync. One graph means one decode and one encode, with sample-accurate cuts and audio fades.
- **Pure planners.** `plan_edit`, `content_box`, `refine_window` and the detector are pure functions over arrays and word lists. That makes the decisions unit-testable without video, and leaves ffmpeg to do only the execution.
- **Unconfirmed is not failed.** Retrying is safe only when nothing can be online. So every uploader saves a mark before its last step, and a lost answer after that mark is looked up, never repeated. The cost is that the owner sometimes has to look.
- **Small numbers are shown as ranges.** `stats.py` gives every share its 95% range (Wilson) and marks groups under 10 decisions as too few to compare. With 21 decisions almost every range includes 50%, which is why no threshold was tuned.
- **Auto-post has to earn being public.** The share of approved clips at the auto-post score decides, counted in code from the owner's own taps. It takes 27 of 30 to unlock and falls back below 8 in 10. Lowering the score starts the count over. Clips made by hand, clips with quality warnings, and the one in eight judged without the learned taste always ask.
- **Experimental paths are labelled.** Code written from API documentation but not yet run against the live service says so in the source (`EXPERIMENTAL`), so its maturity isn't overstated.
