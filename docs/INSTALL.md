# Installing ClipForge

This guide takes you from a fresh machine to clips arriving for review. Budget about 30 minutes, most of it spent creating API keys.

1. [Requirements](#1-requirements)
2. [Install the software](#2-install-the-software) (Windows, Linux, macOS)
3. [GPU acceleration](#3-gpu-acceleration-nvidia) (NVIDIA, optional)
4. [API keys](#4-api-keys): [Twitch](#twitch), [Kick](#kick), [Discord](#discord), [DeepSeek](#deepseek), [YouTube upload](#youtube-upload), [Instagram Reels](#instagram-reels)
5. [Configure what to watch](#5-configure-what-to-watch)
6. [First run](#6-first-run)
7. [Run it in the background](#7-run-it-in-the-background)
8. [Troubleshooting](#8-troubleshooting)

Developer portals change their layouts, so a button may be named slightly differently from what is written here.

---

## 1. Requirements

| | Minimum | Recommended |
| --- | --- | --- |
| OS | Windows 10, Ubuntu 22.04 or macOS 13 | Windows 10/11 or Linux |
| Python | 3.11 | 3.12 |
| CPU | 4 cores | 6+ cores |
| GPU | none (CPU mode, 2 streams) | NVIDIA with 8 GB+ VRAM (NVENC + CUDA) |
| RAM | 8 GB | 16 GB+ |
| Disk | 30 GB free | 150 GB+ on an SSD |
| Internet | 25 Mbps down | ~8 Mbps per stream watched |

ffmpeg must be on your `PATH`. `streamlink` and `yt-dlp` are installed with the Python packages.

## 2. Install the software

### Windows (PowerShell)

```powershell
winget install Git.Git Python.Python.3.12 Gyan.FFmpeg
```

Close PowerShell and open a new one so the `PATH` changes apply, then:

```powershell
git clone https://github.com/yhassan942/clipforge.git
cd clipforge
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[transcribe,youtube-chat]"
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The caption font (Arial Black) ships with Windows.

### Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install -y git ffmpeg python3 python3-venv python3-pip fonts-dejavu-core
git clone https://github.com/yhassan942/clipforge.git
cd clipforge
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[transcribe,youtube-chat]"
```

For the default caption font, install Microsoft's core fonts (`sudo apt install ttf-mscorefonts-installer`). Or set `render.caption_font: "DejaVu Sans"` in `config/settings.yaml`.

### macOS (Homebrew)

```bash
brew install git ffmpeg python@3.12
git clone https://github.com/yhassan942/clipforge.git
cd clipforge
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[transcribe,youtube-chat]"
```

Macs have no NVIDIA GPU, so ClipForge runs in the `cpu` profile: whisper on the CPU and libx264 encoding. That works, but expect slower clips and fewer streams (start with 2).

### What the extras install

| Extra | Adds | Skip it if |
| --- | --- | --- |
| `transcribe` | faster-whisper (captions and live listening), plus the CUDA libraries on Windows | You want no captions (not recommended) |
| `youtube-chat` | chat-downloader for YouTube live chat | You don't watch YouTube streams |
| `dev` | pytest | You won't run the tests |

## 3. GPU acceleration (NVIDIA)

With a recent NVIDIA driver, ClipForge uses:
- **NVENC** to encode clips (`h264_nvenc`), keeping the CPU free for recording;
- **CUDA decoding** (`-hwaccel cuda`) for renders;
- **CUDA whisper** for transcription (CTranslate2 needs cuBLAS and cuDNN for CUDA 12).

**Windows:** the `transcribe` extra installs the CUDA libraries, and ClipForge finds them itself. Update the driver from nvidia.com if `clipforge doctor` reports a GPU line as `skip`.

**Linux:** install the libraries into the virtual environment and point the loader at them. Add the `export` line to your shell profile or service file.

```bash
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
export LD_LIBRARY_PATH=$(python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))')
```

The hardware profile is picked from your VRAM automatically (see the README's Hardware section). To override any part of it, set the value in `config/settings.yaml`:

```yaml
hardware_profile: gpu-8gb
workers:
  max_concurrent_channels: 6
```

If transcription fails on the GPU, ClipForge falls back to the CPU and logs why.

## 4. API keys

Every key is optional and turns on one feature. `clipforge setup` asks for them and saves them to `.env`, which git ignores. Never commit `.env`.

| Key | You need it for |
| --- | --- |
| [Twitch](#twitch) | Twitch streamers, category discovery, viewer-clip evidence |
| [Kick](#kick) | Kick streamers |
| [Discord](#discord) | Reviewing clips from your phone |
| [DeepSeek](#deepseek) | The AI editor (verdicts, cuts, titles, hooks) |
| [YouTube upload](#youtube-upload) | Uploading approved clips automatically |
| [Instagram Reels](#instagram-reels) | Posting approved clips as Reels automatically |

### Twitch

About 5 minutes, free.

1. On https://www.twitch.tv, turn on two-factor authentication (**Settings → Security and Privacy**). Twitch requires it for developer apps.
2. Go to https://dev.twitch.tv/console and click **Register Your Application**.
3. Fill in:
   - **Name:** anything unique, for example `clipforge-<yourname>`
   - **OAuth Redirect URLs:** `http://localhost`
   - **Category:** Application Integration
   - **Client Type:** Confidential
4. Open **Manage** on the new app.
5. Copy the **Client ID**. This is `TWITCH_CLIENT_ID`.
6. Click **New Secret** and copy it straight away. This is `TWITCH_CLIENT_SECRET`.

ClipForge uses app access tokens only: it reads public data and never acts as your account.

### Kick

1. On https://kick.com, turn on two-factor authentication in **Settings → Security**.
2. Go to https://kick.com/settings/developer and click **Create new**.
3. Use `clipforge` as the name, `http://localhost` as the redirect URL, and the read scopes only.
4. Copy the **Client ID** (`KICK_CLIENT_ID`) and **Client Secret** (`KICK_CLIENT_SECRET`).

### Discord

About 10 minutes. Clips arrive in a private channel with review buttons.

**Server and bot**
1. In Discord, create a server for yourself (**+ → Create My Own**) with a text channel such as `#clips`.
2. At https://discord.com/developers/applications, click **New Application** and name it.
3. On the **Bot** tab, click **Reset Token** and copy the token. This is `DISCORD_BOT_TOKEN`; treat it like a password.
4. On the same tab, turn on **Message Content Intent** (the `!` commands need it).

**Invite it**

5. Go to **OAuth2 → URL Generator**. Tick the `bot` scope and these permissions: View Channels, Send Messages, Embed Links, Attach Files, Read Message History.
6. Open the generated URL and add the bot to your server.

**IDs**

7. Turn on **User Settings → Advanced → Developer Mode**.
8. Right-click the channel and choose **Copy Channel ID**. This is `DISCORD_APPROVAL_CHANNEL_ID`.
9. Right-click your own name and choose **Copy User ID**. This is `DISCORD_OWNER_USER_ID`. Only this user can press the buttons.
10. Allow DMs from the server (right-click the server icon, then **Privacy Settings**). Approved clips are sent to you in a DM, with the caption.

Without Discord, review clips in the dashboard at http://127.0.0.1:8000.

### DeepSeek

1. Create an account at https://platform.deepseek.com, add credit, and create an API key.
2. Paste it as `DEEPSEEK_API_KEY`.

The editor makes one short call per candidate and a second, longer one for those that survive, with frames attached. The default spend limit is $3 a day (`rank.daily_cost_cap_usd`). Past the limit, or with no key, nothing is rendered: moments are held for up to 15 minutes, then dropped. The model name is `rank.model`. If it isn't offered, ClipForge picks the newest available "flash" model.

### YouTube upload

This is optional. Uploads are **private** as shipped, so you can check the first one in YouTube Studio. After that, set `publish.youtube_privacy: public` in `config/settings.yaml` to publish approved clips directly. Google no longer requires an audit for public uploads.

1. At https://console.cloud.google.com, create a project and enable the **YouTube Data API v3**.
2. Under **OAuth consent screen**, choose **External** and add your own Google account as a **test user**.
3. Under **Credentials**, create an **OAuth client ID** of type **Desktop app** and download the JSON.
4. Save it as `config/youtube_client_secret.json` (git ignores it).
5. Run `clipforge youtube-connect` and allow access in the browser that opens. It asks to upload, and to read, which is how ClipForge sees whether YouTube accepted a video. Without the read permission uploads still work, but a refused video is not noticed. Clips you approved before this are not sent by themselves: `clipforge upload` lists them, and `clipforge upload --all` sends them.

While the consent screen is in Testing mode, the login expires every 7 days; `clipforge doctor` warns two days ahead. Publishing the consent screen (**Publish app**) removes that limit; connect again afterwards. A project may upload 100 videos a day.

You only need Google's audit form to go above the default daily quota.

### Instagram Reels

This is optional, and Reels are public as soon as they are posted.

1. In the Instagram app, switch the account to a **professional** account (Creator or Business) and link it to a **Facebook Page** you manage.
2. At https://developers.facebook.com, create an app and add the Instagram API **with Facebook Login**. Your own account needs only standard access.
3. Open the **Graph API Explorer**, choose your app, and generate a **user access token** with `instagram_basic`, `instagram_content_publish`, `pages_show_list` and `pages_read_engagement`. Allow only the Page from step 1.
4. Within the hour, run `clipforge instagram-connect` and paste the app ID, the app secret (**App settings > Basic**) and that token.

The login is saved as `config/instagram.token.json` (git ignores it). The app secret is not kept.

### Save the keys

```bash
clipforge setup
```

It asks for each value (press Enter to skip one), writes `.env`, and runs the checks. You can also copy `.env.example` to `.env` and edit it by hand.

## 5. Configure what to watch

**`config/watchlist.yaml`** lists the streamers you care about most. They get the recording slots first.

```yaml
- name: Kai Cenat               # used in titles and captions
  priority: 1                   # 1 = highest
  channels:
    - {platform: twitch, handle: kaicenat}
  categories: []                # [] = clip whatever they stream

- name: Some YouTuber
  priority: 2
  channels:
    - {platform: youtube, handle: SomeChannelHandle}
  title_keywords: ["minecraft"] # YouTube has no category, so match the title
```

**`config/discovery.yaml`** fills the remaining slots with the most-watched live Twitch streams in the categories you list:

```yaml
categories:
  - {name: "Just Chatting", platforms: [twitch], weight: 1.0, min_viewers: 15000}
  - {name: "Fortnite",      platforms: [twitch], weight: 1.5, min_viewers: 5000}
```

Category names must match Twitch's exactly. Then check every handle:

```bash
clipforge watchlist verify
```

## 6. First run

```bash
clipforge doctor     # every required line OK; 'skip' lines are optional features
clipforge start
```

Leave it running. You will see "Now watching ..." in the console and in Discord. Clips start arriving once a stream has been watched for a couple of minutes (the detector needs a baseline) and something actually happens.

**Test without waiting for a live moment:**

```bash
clipforge replay https://www.twitch.tv/videos/<vod-id> --streamer "Name" --category "Just Chatting"
clipforge replay path/to/recording.mp4 --streamer "Name"
```

`replay` runs the same detector and pipeline over a recording. Add `--from 1:02:00 --to 1:10:00` to download only that part, or `--popular 5` for only the moments its viewers liked most.

**What to watch while it runs:**
- **`!status`** in Discord, or the dashboard, shows each stream's hype against its threshold, chat volume, viewer clips, whether live listening is on, and a pipeline line (candidates, no evidence, editor skipped, rendered, dropped, failed, timed out).
- **The console** logs each decision with its reason: `CANDIDATE (...)`, `no clip, not enough evidence`, `SKIP <streamer>: score 55 | <what happens> | <why>`.

## 7. Run it in the background

**Windows:** start at login and restart on crash, using Task Scheduler:

```powershell
.\scripts\install_service.ps1
```

**Linux:** use a systemd user service. Save this as `~/.config/systemd/user/clipforge.service`, adjusting the paths:

```ini
[Unit]
Description=ClipForge
After=network-online.target

[Service]
WorkingDirectory=%h/clipforge
ExecStart=%h/clipforge/.venv/bin/clipforge start
Restart=always
RestartSec=60

[Install]
WantedBy=default.target
```

Then enable it:

```bash
systemctl --user enable --now clipforge
loginctl enable-linger $USER    # keep running after you log out
```

## 8. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `clipforge` not found | Activate the virtual environment (`.venv\Scripts\Activate.ps1` or `source .venv/bin/activate`). |
| `ffmpeg` FAIL in doctor | Install ffmpeg and open a new terminal so `PATH` updates. |
| GPU lines are `skip` | Update the NVIDIA driver. On Linux, set `LD_LIBRARY_PATH` as in section 3. |
| No clips appear | Check `!status`. Many "no evidence": set `signals.min_signals: 1`. Many "editor skipped": lower `rank.min_score_to_render`. Hype never near threshold: lower `detection.default_threshold`. |
| Clips are dull | Raise `rank.min_score_to_render`, and reject bad clips with a reason; the editor learns from them. |
| `dropped (stale)` or `timed out` in `!status` | The machine is behind. Lower `workers.max_concurrent_channels` or set `signals.live_transcript: false`. |
| `listening off` | Whisper is on the CPU (see section 3), so live listening turned itself off. |
| Wrong crop on a screen share | Press **Layout** on the clip. `FACECAM_FIT` shows the whole screen under the facecam. |
| Captions in the wrong font | Install the font set in `render.caption_font`, or change it. |
| A post is "unconfirmed" | The upload was sent but the answer got lost. Look at the account, then press **It is up** or **Not there, post again** in the dashboard. |
| Nothing uploads | Run `clipforge doctor`: it tries each login. |
| Discord buttons do nothing | `DISCORD_OWNER_USER_ID` must be your user ID, and Message Content Intent must be on. |
| A Kick or YouTube stream is not detected | These paths are experimental. Run `clipforge watchlist verify` and open an issue with the output. |

Logs are written to `data/logs/`.
