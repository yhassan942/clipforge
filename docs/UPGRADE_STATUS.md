# Upgrade status

**Current stage:** 2, code done, **exit check NOT met** after three attempts. Owner to choose the settings.

## Stage 2 gate (tuning set, `clipforge eval --gate-only`, $0). Target: keep 17 of 18, drop 15 of 30
| | Keeps good | Drops bad | AI calls per hour |
| --- | --- | --- | --- |
| Before | 3 | 20 | not measured |
| Fixes, old thresholds (in `settings.yaml` now) | 6 | 26 | 4.5 |
| Middle thresholds | 12 | 20 | 27 |
| Generous thresholds | 16 | 14 | 73 |

Tried: thresholds; tighter spacing with a shorter warm-up; richer sound features (no better than chance
on unseen channels). Settings aimed at 90% kept 16 of 18 and dropped 10 of 30 on channels not tuned on.

## Stage 1 baseline (tuning set, 18 good and 30 bad, `clipforge eval`)
Precision 1 of 2 (50%), recall 1 of 18 (6%), $0.0018 per judged candidate. Good moments lost at: detector
10, evidence gate 5, AI editor 2. 29 of 48 moments have no chat log. Second run identical, $0.

- Labels: 78 done: 20 good, 53 bad, 5 skipped. Tests: 166 pass.
- Old live run (Nov 16, old code): 0 approved, 16 rejected, 1 pending.

## Decisions
- Nov 16 footage, log and database are copied to `data/archive/2026-11-16` (24.5 GB, hash-checked).
- Moments come from peaks the live run stored and from viewer-clip bursts. Channels are never split.
- `eval` leaves out the owner's past approvals and rejections: they change over time, and some are
  about moments in the test set.
- No verdict, no render, also for `!clip` and `replay --force`. Pillow measures text.

## Open
- **Held-back set has only 2 good moments** (23 bad). Too few for Stage 3's final check. Add moments
  from new channels, with chat, before then.
- **Chat.** 57 of the 87 automatic moments from Nov 16 needed chat to trigger. TwitchDownloaderCLI
  1.56.7 (owner approved, hash checked, in `data/tools`) recovered it for 20 of 32 recordings. None for
  lacy, plaqueboymax, angryginge13, wehoopinx: their VODs are gone. `eval` counts moments without chat.
- When the recorder restarts, a snapshot across the gap has its peak time shifted, live too.
- Facecam crop is loose on some streams (Stage 4). Held moments are lost on a restart.
- Owner's earlier edits (Just Chatting) are in `git stash` on `phase-1`.
