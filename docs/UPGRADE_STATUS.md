# Upgrade status

**Current stage:** 3 in progress. Stage 2 closed with its **target missed** by one moment on each side.

## Stage 3 so far (tuning set only; the held-back set has not been scored)
- Triage, then a judge that must prove its claim; score computed in code. The old editor passed 2 good, 0 bad.
- Fast judge (on now): passes 11 good, 5 bad of 32; $0.0025 and 6,700 tokens per moment.
- Judge that thinks (`rank.judge_thinks`): 11 good, 3 bad; $0.0095 and 13,500 tokens. Target: 13 good, at most 3 bad.
- Waiting for the owner: thinking on or off, 64 held-back labels (`/label`), optional reasons (`/why`).

## Stage 2 gate (tuning set, `clipforge eval --gate-only`, $0). Target: keep 17 of 18, drop 15 of 30
| | Keeps good | Drops bad | AI calls per hour |
| --- | --- | --- | --- |
| Before | 3 | 20 | ? |
| Fixes, old thresholds | 6 | 26 | 4.5 |
| Middle thresholds | 12 | 20 | 27 |
| **Generous (in `settings.yaml` now)** | 16 | 14 | 73 |

Full eval after Stage 2: precision 2 of 2, recall 2 of 18 (11%), $0.0018 per judged candidate. The old
editor rejected 14 of the 16 good moments it saw.

## Stage 1 baseline (tuning set, 18 good and 30 bad, `clipforge eval`)
Precision 1 of 2 (50%), recall 1 of 18 (6%), $0.0018 per judged candidate. Good moments lost at: detector
10, evidence gate 5, AI editor 2. 29 of 48 moments have no chat log. Second run identical, $0.
Labels: 20 good, 53 bad, 5 skipped. Tests: 199 pass.

## Decisions
- Nov 16 footage, log and database: verified copy in `data/archive/2026-11-16` (24.5 GB).
- Moments come from peaks the live run stored and from viewer-clip bursts. Channels are never split.
- `eval` leaves out past approvals and rejections; some are about moments in the test set.
- No verdict, no render, also for `!clip` and `replay --force`. Pillow measures text.

## Open
- Held-back set: 2 good, 23 bad, plus 64 new unlabeled moments from 8 channels.
- **Chat** recovered for 20 of 32 recordings with TwitchDownloaderCLI (`data/tools`, owner approved). The
  VODs of lacy, plaqueboymax, angryginge13 and wehoopinx are gone.
- When the recorder restarts, a snapshot across the gap has its peak time shifted, live too.
- Facecam crop is loose on some streams (Stage 4). Held moments are lost on a restart.
- Owner's earlier edits (Just Chatting) are in `git stash` on `phase-1`.
