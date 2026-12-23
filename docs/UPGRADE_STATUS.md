# Upgrade status

**Current stage:** 3 in progress. Stage 2 closed with its **target missed** by one moment on each side.

## Stage 3 so far (tuning set only; the held-back set has not been scored)
- Triage, then a judge that must prove its claim; score computed in code. On the 32 moments past the gate it
  says "post" to 11 of 16 good and 5 of 16 bad (old editor: 2 and 0). Best guess on unseen channels: 11 of 18
  good kept, 8 to 10 bad. Target: 13 of 18 kept, at most 1 in 5 bad.
- 3x3 sheet: same quality, 6,100 tokens instead of 8,300. Examples: no clear gain yet. API spend: about $0.32.
- Waiting for the owner: reasons for 12 good moments (`/why`), labels for 64 new held-back moments (`/label`).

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
Labels: 20 good, 53 bad, 5 skipped. Tests: 197 pass.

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
