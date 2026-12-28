# ClipForge

**Real-time highlight detection and vertical clip generation for live streams.**

ClipForge watches live streams on Twitch, Kick and YouTube while they are happening. It detects the moments worth clipping, has a multimodal AI editor decide which ones are actually entertaining, and renders each one as a captioned 9:16 short (jump cuts, a cold open and word-by-word captions included), ready for TikTok, YouTube Shorts or Reels. You approve or reject each clip with one tap in Discord or in a local dashboard.

It works for any streamer and any category: gaming, Just Chatting, IRL, sports watch-alongs. Everything runs on your own machine.

[![tests](https://github.com/yhassan942/clipforge/actions/workflows/tests.yml/badge.svg)](https://github.com/yhassan942/clipforge/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![Platforms](https://img.shields.io/badge/streams-Twitch%20%7C%20Kick%20%7C%20YouTube-6441a5) ![OS](https://img.shields.io/badge/OS-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey) ![License](https://img.shields.io/badge/license-MIT-green)

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Engineering highlights](#engineering-highlights)
- [Platform support](#platform-support)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Hardware](#hardware)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations and roadmap](#limitations-and-roadmap)

For a deeper look at the design, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For step-by-step setup on Windows, Linux or macOS, see [docs/INSTALL.md](docs/INSTALL.md).

## What it does

- **Watches many streams at once.** It keeps a list of priority streamers and also finds the hottest live streams in categories you choose. It records each one into a rolling 15-minute buffer on disk.
- **Detects moments in real time.** Chat activity, the streamer's loudness and on-screen motion are each compared with that stream's own recent baseline, then combined into one "hype" score per second.
- **Requires evidence before clipping.** A spike is only a candidate. A clip goes ahead only when independent signals agree: viewers clipping it themselves, the streamer saying "clip that" or reacting out loud, chat actually laughing, a voice spike, a sharp change on screen.
- **Edits like a person would.** An LLM editor looks at the transcript, still frames, the two minutes of context before the moment, and the evidence. It decides whether to post, where to cut, which second is the payoff, and writes the title and hook.
- **Writes the post.** A separate AI call writes the hook, title and a caption in one of five styles, plus hashtags on the clip's topic. Code rejects made-up numbers and names, banned phrases and half sentences, then adds reach tags such as `#fyp` within each platform's limit (5 on TikTok and Instagram, up to 12 on YouTube). All of it can be edited in Discord.
- **Renders a finished short.** The render adds a facecam-aware vertical layout, cuts dead air, opens on a one-second flash of the payoff when that spoils nothing, punches in on the punchline, burns in karaoke-style captions and normalizes loudness to -14 LUFS. It uses NVENC when there is an NVIDIA GPU.
- **Keeps a human in the loop.** Every clip goes to Discord with Approve, trim (±3 s), Layout, Edit words and Reject buttons. Rejections carry a reason, which you can explain in your own words, and the last approvals and rejections are fed back to the AI editor as examples of what this channel wants. After every few decisions the AI also writes short rules about your taste. Code keeps only the rules your real choices support, and moves the score of new clips by how often you approved similar ones.
- **Publishes.** Approved clips go into a saved posting queue for YouTube Shorts and Instagram Reels, with retries and no posting limit of its own (YouTube and Instagram have theirs; posts over it wait). A restart in the middle of an upload neither loses the post nor makes it twice, and a post whose answer got lost is marked "unconfirmed" and is never sent again without you. For TikTok, Facebook and X you get the file and caption to post by hand. YouTube is tested with real private uploads, including one killed twice on the way. Instagram is experimental: tested against a fake platform, not yet with a real account.
- **Can post without you, carefully.** Auto-post mode is off by default. It takes only clean clips above a separate, higher score. At most 6 a day go out per platform, an hour apart (`publish.auto_per_day`, `publish.auto_gap_minutes`). They stay private until you have approved 27 of the last 30 clips at that score, and go private again if that falls below 8 in 10.

## How it works

```mermaid
flowchart LR
    subgraph Watch["Discovery"]
        W[Watchlist + category discovery<br/>Twitch / Kick / YouTube APIs]
    end
    subgraph Session["Per-stream session"]
        R[Recorder<br/>streamlink → ffmpeg<br/>15-min ring buffer]
        S[Signals<br/>chat · loudness · motion<br/>robust z-scores]
        D[Detector<br/>state machine,<br/>self-calibrating]
        E{Evidence gate<br/>viewer clips · speech cues ·<br/>voice · chat reactions · motion}
        LT[Live transcriber<br/>whisper, low priority]
    end
    subgraph Pipeline["Clip pipeline (worker pool)"]
        T[Transcribe snapshot<br/>word timestamps]
        A[AI triage, then judge<br/>transcript + frames +<br/>context → JSON ratings]
        P[Edit plan<br/>jump cuts · cold open · zoom]
        F[Framing<br/>content box · layout]
        X[Render<br/>one ffmpeg filter graph<br/>NVENC / x264]
    end
    subgraph Review
        DC[Discord bot / dashboard<br/>approve · trim · re-layout]
        PB[Posting queue<br/>YouTube / Instagram / bundle]
    end
    W --> R
    R --> S --> D --> E
    R --> LT --> E
    E -- passes --> T --> A
    A -- post --> P --> F --> X --> DC --> PB
    A -- skip --> Z[logged with reason]
    DC -- approvals / rejections --> A
```

On a mid-range GPU, a moment goes from "the streamer screamed" to a finished clip in Discord in roughly one to two minutes. A good part of that is a deliberate 25-second wait for reactions to land.

## Engineering highlights

These are the problems that took the most thought, and how they were solved.

### 1. Recording on a wall clock, not a file offset
Each stream is piped from `streamlink` into ffmpeg's segment muxer as 10-second `.ts` files in a 90-segment ring buffer, so disk use per stream is constant. Every segment is stamped with wall-clock start and end times. Chat messages, audio and motion are therefore all on one clock, and a clip is just "give me 14:02:31 to 14:03:28". The snapshot is assembled from whichever segments cover it, without re-encoding. When the recorder stalls, that is detected from the newest file's modification time rather than from polling intervals. This stopped healthy recorders being restarted after the event loop was briefly busy.

### 2. Statistics that survive spikes
Raw chat speed differs by 100× between a 2,000-viewer stream and a 200,000-viewer stream. Each signal is turned into a robust z-score against that stream's last five minutes, using the median and MAD instead of the mean and standard deviation, so a single spike doesn't inflate its own baseline. Chat is filtered first: bots, `!commands`, and sub/raid notices are dropped, and laughing or shocked reactions are counted separately from ordinary messages. The detector is a small state machine (idle → candidate → emit) with a settle window and a cooldown. A peak at least twice as big can override the cooldown. Each stream's threshold calibrates itself from its own hype history, aiming at a target trigger rate.

### 3. Evidence over volume
The first version clipped whenever chat got fast, and the clips were dull. Fast chat often means nothing more than a giveaway or a raid. The fix was an evidence gate. After a peak, the session waits about 25 seconds and then checks five independent sources:

| Signal | Source | Strength |
| --- | --- | --- |
| Viewer clips | Twitch Clips API, polled every 30 s, compared with this stream's normal clip rate | Burst = passes alone |
| "Clip that" | Live transcript of every segment | Passes alone |
| Streamer reaction ("no way", "oh my god") said on its own, not mid-sentence | Live transcript, phrase list in `config/speech_cues.yaml` | One signal |
| Voice spike | Loudness z-score near the peak | One signal |
| Chat reacting, not just fast | Share of laughing or shocked messages, plus chat z-score | One signal |
| Sharp change on screen | Keyframe motion z-score | One signal |

Otherwise two different groups must agree: the streamer (voice and words), the audience (chat and viewer clips) or the screen (motion). A loud "oh my god" is one voice, so it counts once. Voice and chat are averaged over five seconds, so a lone spike counts less. A burst of viewer clips that no candidate explains starts a candidate by itself, which catches moments the detector missed.

### 4. Sharing one GPU between live listening and clip jobs
Whisper transcribes every 10-second segment of every stream, so the system can hear the streamer react, and it also transcribes each clip in full. Both use one loaded model. Clip jobs register intent before they wait for the GPU, and the live transcriber yields while any clip job is waiting. When the live transcriber falls behind, it drops old segments per stream rather than building a backlog, because fresh speech is worth more than complete speech. On a CPU-only machine it switches itself off.

### 5. An AI editor that degrades gracefully
The editor (DeepSeek, through the OpenAI-compatible SDK) works in two calls. A short triage call drops clear misses. Survivors go to a judge, which sees up to nine frames around the payoff, argues for and against the clip, and must back its claim with a quote or a frame that code can check. Each call gets one contact sheet of frames, the transcript with timestamps, two minutes of prior context, the evidence lines, any viewer clip titles, chat, and the channel's recent approvals and rejections. The judge returns validated JSON: verdict, ratings, cut points, payoff second, framing, title, hook and hashtags. Code computes the score from the ratings, applies a minimum to each, and stores a reason for every rejection. If a call fails, it is retried once with the frames. If there is still no verdict, the moment is held and retried until it goes stale; nothing is rendered without one. A daily cost cap is enforced from logged token usage.

### 6. Editing as a pure function compiled to one ffmpeg graph
`plan_edit()` takes the cut, the word timings, the quiet intervals (50 ms RMS against the clip's own median) and the payoff second, and returns an ordered list of pieces. It cuts gaps that are both wordless and quiet, so a scream is never cut. It protects the payoff, removes at most 40% of the clip, adds a cold open when the setup is longer than six seconds and the payoff is visual and spoils nothing, and adds a punch-in zoom on the payoff. `add_beats()` then changes the zoom a little, between words, wherever nothing has changed for five seconds. Because it is pure, it is unit-tested without ffmpeg. The renderer then compiles the plan into a single `filter_complex`: layout once per input, `split`/`trim` per piece, 10 ms audio fades at every cut, `concat`, subtitles, then `loudnorm`. The cold open reads its own copy of the input, so `split` never has to buffer out-of-order frames. Caption timings are remapped onto the edited timeline.

### 7. Vertical framing that never hides the content
Faces come from YuNet, a 230 KB model that ships with the project and runs on the CPU. The webcam's real border is found from the straight edges around the face that stay put while everything else moves; when that is not clear, the whole screen shows. There are four layouts: facecam over gameplay, facecam over the full screen, full frame over a blur, and a face-centred crop. Before laying out, `content_box()` finds flat bars around the picture (black or any solid colour, such as a 4:3 game or a screen-share window) and crops them away. One small AI call, separate from the judge, says what must stay visible. The crop is placed on it, or on the movement when there is no answer, and a clip where it does not fit gets the whole-screen layout. The facecam is always cut from the full frame, so a cam sitting in a black bar is never lost.

Every finished clip is then checked: text inside the safe area and off the faces, the streamer's face in the frame, nothing important cropped off, no frozen picture, no missing sound. A crop that fails is rendered again as the whole screen. What is still wrong is shown on the clip in Discord and stops it from posting by itself. `clipforge framing` runs the same path on ten saved moments and makes a contact sheet.

### 8. Built to run unattended for hours
- **Cheap motion detection.** Motion is computed from keyframes only (`-skip_frame nokey`), about 50× cheaper than a full 1080p60 decode, which had been pegging the CPU.
- **Render fallback chain.** Renders try GPU decode with a fast seek, then CPU decode, then an exact seek. A render with no video stream counts as a failure; a fast seek can silently skip every keyframe.
- **Atomic file writes.** Every render goes to a temporary file and is swapped in, so nothing ever reads a half-written clip. Re-renders take a per-clip lock.
- **Bounded jobs.** Each clip job has a timeout. Stale jobs are dropped and counted, never silently, and `!status` reports candidates, evidence failures, editor skips, renders, drops and timeouts.
- **Storage and logging.** SQLite runs in WAL mode with in-place column migrations. Logging goes through a queue so a blocked console can't freeze the event loop. A disk cap triggers automatic cleanup.

## Platform support

| Platform | Live status | Recording | Chat | Viewer clips (evidence) | Discovery | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Twitch | Helix API | streamlink | IRC (anonymous) | Clips API | Top streams by category | Tested in live runs |
| Kick | Public API v1 | streamlink | Pusher websocket | – | – | Experimental |
| YouTube | yt-dlp | streamlink | chat-downloader (optional) | – | – | Experimental |

Kick and YouTube streams are clipped from speech, voice, chat and motion evidence. Code paths not yet run against the live service are marked `EXPERIMENTAL` in the source.

## Quick start

You need Python 3.11+, ffmpeg and Git. An NVIDIA GPU is optional but strongly recommended. The full guide, with platform-specific steps and how to get every API key, is in **[docs/INSTALL.md](docs/INSTALL.md)**.

```bash
git clone https://github.com/yhassan942/clipforge.git
cd clipforge
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[transcribe,youtube-chat]"

clipforge setup                      # paste your API keys; writes .env
clipforge doctor                     # checks ffmpeg, GPU, keys, disk
# edit config/watchlist.yaml and config/discovery.yaml
clipforge watchlist verify
clipforge start                      # dashboard at http://127.0.0.1:8000
```

Only Python, ffmpeg and streamlink are required. Each API key turns on one feature, and `clipforge doctor` shows which are on:

| Key | Enables | Without it |
| --- | --- | --- |
| Twitch app | Twitch streamers, discovery, viewer-clip evidence | Twitch is skipped |
| Kick app | Kick streamers | Kick is skipped |
| Discord bot | Phone approvals and commands | Review in the local dashboard |
| DeepSeek | AI editor, titles, hooks | None: moments are held and expire unrendered |
| YouTube OAuth | Automatic Shorts upload | Post from the ready-made bundle |
| Instagram (Meta app) | Automatic Reels | Post from the ready-made bundle |

## Usage

| Command | What it does |
| --- | --- |
| `clipforge setup` | Saves API keys to `.env` (and installs ffmpeg with winget on Windows) |
| `clipforge doctor` | Checks dependencies, GPU, disk space, whether each account really works, and which posts wait for you |
| `clipforge start` | Watches, detects, clips and posts for review until Ctrl+C |
| `clipforge watchlist verify` | Checks every handle in the watchlist against the live platforms |
| `clipforge replay <file or VOD URL> --streamer NAME --category CATEGORY` | Runs the same pipeline over a recording, for testing and tuning |
| `clipforge replay <VOD URL> --from 1:02:00 --to 1:10:00` | The same, downloading only that part |
| `clipforge replay <VOD URL> --popular 5` | Only the moments viewers replayed (YouTube) or clipped (Twitch) most. The AI editor still judges each one |
| `clipforge stats` | How often you approve clips, by score, kind, signals and streamer, with how sure each number is |
| `clipforge label`, `clipforge eval` | Label moments, then measure precision, recall and cost. `eval --split mine` replays the clips you decided |
| `clipforge longcut NAME` | Joins a streamer's best clips of the last 24 hours into one 61–90 s video |
| `clipforge youtube-connect` | One-time OAuth login for automatic YouTube upload |
| `clipforge instagram-connect` | Connects an Instagram professional account for automatic Reels |

**In Discord:** each clip arrives with the reason it was picked, the AI editor's summary, a 720p preview and buttons for Approve, Start ±3 s, End ±3 s, Layout, Edit words (title, hook, caption, hashtags) and Reject. Channel commands: `!status`, `!clip <streamer>` (clip the last minute now), `!top`, `!longcut <streamer>`, `!pause [streamer]`, `!resume [streamer]`. Posting: `!posts` (the queue; `!posts retry <number>` for a failed post, `!posts confirm <number>` or `!posts repost <number>` for one that may be online), `!autopost on|off`, `!pause posting` (stops every platform at once) and `!resume posting`. Clips wait 12 hours for your answer (`approval.expire_minutes`), and the buttons keep working after a restart.

**Dashboard:** `http://127.0.0.1:8000` shows live sessions, hype, the pipeline counters and recent clips with approve and reject. It also shows the posting queue, with the switch between "Ask me" and "Auto-post" and a button that pauses all posting. Posts that need you come first. A quality section shows the numbers of `clipforge stats`. It binds to localhost only.

## Configuration

Everything is in `config/`, and every option is commented.

| File | Controls |
| --- | --- |
| `settings.yaml` | Buffer size, detection, evidence rules, clip length, edits, render quality, AI editor (model, minimum score, cost cap), storage limits, posting (privacy, retries, auto-post score) |
| `watchlist.yaml` | Priority streamers, their channels on each platform, and categories to clip them in |
| `discovery.yaml` | Categories to search for popular live streams, minimum viewers, slots |
| `speech_cues.yaml` | Phrases that count as the streamer reacting, or asking for a clip |
| `hype_tokens.yaml` | Chat emotes and words that count as a reaction |
| `category_hints.yaml` | What kind of moment works in each category (fed to the AI editor) |
| `glossary.yaml` | Fixes for names the transcriber gets wrong |

Common tuning:
- **Clip volume** is controlled by `rank.min_score_to_render` (default 50). There is no hourly cap: the editor's score decides.
- **Evidence strictness** is `signals.min_signals` (default 2).
- **Edits:** each of `edit.jump_cuts`, `edit.cold_open` and `edit.zoom_on_payoff` can be turned off.

## Hardware

`hardware_profile: auto` reads the GPU's VRAM with `nvidia-smi` and picks a profile. Anything set in `settings.yaml` overrides it.

| Profile | VRAM | Whisper model | Streams at once |
| --- | --- | --- | --- |
| `gpu-small` | < 6 GB | large-v3-turbo, int8 | 4 |
| `gpu-8gb` | 6–12 GB | large-v3-turbo, int8 | 8 |
| `gpu-16gb` | 12–20 GB | large-v3-turbo, fp16 | 10 |
| `gpu-24gb` | 20 GB + | large-v3, fp16 | 12 |
| `cpu` | no NVIDIA GPU | small, on CPU | 2 |

Recording is a stream copy, so the CPU cost per stream is low. Bandwidth is roughly 6–8 Mbps per 1080p60 stream, and each stream's buffer uses about 1 GB of disk.

## Project structure

```
clipforge/
├── cli.py               Typer CLI: setup, doctor, start, replay, longcut, watchlist verify
├── supervisor.py        Top-level orchestration: sessions, priority job queue, worker pool, stats
├── session.py           One live stream: recorder + chat + viewer clips, feeding the gate
├── gate.py              Detector and evidence rules, shared by live and replay
├── testset.py           Picks and splits the moments to label
├── label.py             The labeling page (`clipforge label`)
├── evaluate.py          Precision, recall and cost against the labels (`clipforge eval`)
├── capture.py           streamlink → ffmpeg ring buffer on a wall clock; stall detection
├── chat.py              Twitch IRC, Kick websocket, YouTube chat readers
├── signals.py           Chat filtering, robust z-scores, hype fusion
├── detect.py            Moment state machine and threshold calibration
├── live_transcript.py   Rolling transcript, speech cues, low-priority GPU transcriber
├── watch/               Platform API clients, watchlist and discovery scheduling
├── pipeline/
│   ├── process.py       Moment → finished clip, end to end
│   ├── transcribe.py    faster-whisper with GPU priority and CPU fallback
│   ├── rank.py          Multimodal AI editor, JSON validation, no verdict without frames
│   ├── look.py          What must stay visible when the clip is cropped
│   ├── package.py       Hook, title, caption and hashtags, checked in code
│   ├── window.py        Word-aligned cut selection
│   └── quality.py       Frozen/black screen and silence checks
├── render/
│   ├── edit.py          Pure edit planner: jump cuts, cold open, zoom; caption remapping
│   ├── framing.py       Bars around the picture, crop position, choice of layout
│   ├── facecam.py       Faces and the webcam's real border (YuNet, OpenCV)
│   ├── captions.py      ASS karaoke captions, hook and context cards
│   ├── compose.py       Framing, edit, text, render and check of one clip
│   ├── check.py         Automatic checks of the finished clip
│   └── render.py        Layouts and the single-graph ffmpeg renderer
├── approve.py           Discord bot: review buttons, trims, re-layout, commands
├── dashboard.py         FastAPI local dashboard
├── db.py                SQLite (WAL) storage with migrations
├── longcut.py           Multi-clip compilations
├── publish.py           Posting bundles
├── posting.py           Posting queue, auto-post mode, its limits and its safety lock
├── stats.py             Clip quality from your decisions (`clipforge stats`, dashboard)
├── health.py            Do the accounts work, and what waits for you (`clipforge doctor`)
├── popular.py           Parts of a VOD, and the moments its viewers liked
├── youtube.py           YouTube Data API upload
└── instagram.py         Instagram Reels publishing
config/                  All settings, documented in place
tests/                   pytest suite, including real ffmpeg renders on synthetic video
docs/                    Install guide and architecture notes
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite has 620 tests. The pure logic (signal statistics, detector state machine, evidence rules, edit planner, caption remapping, framing detection, prompt construction, JSON parsing) is tested directly. The ffmpeg paths are tested against synthetic video generated on the fly: recording segments, keyframe motion, quiet-interval detection, every layout, multi-piece edits, bar cropping, and the fallback when a fast seek misses every keyframe. External services (LLM, Discord, platform APIs) are replaced with fakes, including a model that fails on images, to test that later calls still get them. Render-heavy tests skip themselves when ffmpeg is not installed.

## Limitations and roadmap

- Kick and YouTube live paths are experimental (see the platform table).
- Posting to TikTok, Facebook and X is manual from the bundle. YouTube uploads use `publish.youtube_privacy` (private as shipped). Instagram has no private option, so auto-posts skip it until the 27 of 30 is reached.
- Transcription and captions are English-first. Whisper supports other languages through `transcribe.language`.
- The AI's score does not predict the owner's taste yet: 57% where a coin gives 50%, on 21 decisions. Auto-post is therefore off.
- When two people sit far apart, the whole screen shows. Cropping to the speaker was tried on real footage and was not reliable (docs/AUDIT.md).
- Planned: per-streamer taste profiles, A/B titles from posting analytics, and multi-GPU job routing.

Clips are made from other creators' streams. Follow each platform's terms and the creators' wishes when you post.

## License

MIT. See [LICENSE](LICENSE).

Built by [Youssef Hassan](https://github.com/yhassan942).

The face model in `clipforge/models` is YuNet from the OpenCV model zoo, MIT licensed; its license is next to it.
