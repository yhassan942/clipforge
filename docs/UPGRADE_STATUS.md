# Upgrade status

**Current stage:** 1 finished. Stage 2 not started.

## Baseline (tuning set, 18 good and 30 bad, `clipforge eval`)
| | Result |
| --- | --- |
| Precision | 1 of 2 passed were good (50%) |
| Recall | 1 of 18 good kept (6%) |
| Gate | keeps 3 of 18 good (17%), drops 20 of 30 bad (67%) |
| Good moments lost at | detector 10, evidence gate 5, AI editor 2 |
| Per judged candidate | 5,192 tokens, $0.0018 |

Second run: identical, $0. 29 of the 48 moments have no chat log. With chat, the gate kept 1 of 9 good.

- Labels: 78 done: 20 good, 53 bad, 5 skipped. Tests: 131 pass.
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
- Stage 2 must keep 90% of good moments, but 10 of 18 never reach the gate, so the detector has to
  change too, not only the evidence rules.
- **Chat.** 57 of the 87 automatic moments from Nov 16 needed chat to trigger. TwitchDownloaderCLI
  1.56.7 (owner approved, hash checked, in `data/tools`) recovered it for 20 of 32 recordings. None for
  lacy, plaqueboymax, angryginge13, wehoopinx: their VODs are gone. `eval` counts moments without chat.
- Replay with chat found 4 of 6 live moments in the tuning recordings measured so far.
- When the recorder restarts, a snapshot across the gap has its peak time shifted, live too.
- Facecam crop is loose on some streams (Stage 4). Held moments are lost on a restart.
- Owner's earlier edits (Just Chatting) are in `git stash` on `phase-1`.
