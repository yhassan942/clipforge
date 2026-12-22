# Upgrade status

**Current stage:** 1, code done. Waiting for labels (`clipforge label`), then the baseline.
Stage 0 finished in `53ca569`.

## Numbers
- Tests: 131 pass (98 at the start, 113 after Stage 0).
- Test set: 78 moments, 11 channels. Tuning 51 (9 channels), held back 27 (jasontheween, angryginge13).
- Labels: 0 of at least 60. Need 20 good and 20 bad.
- Baseline precision and recall: not measured yet.
- Old live run (Nov 16, old code): 0 approved, 16 rejected, 1 pending.
- A call with 8 frames costs about $0.0013 to $0.002.

## Decisions
- Nov 16 footage, log and database are copied to `data/archive/2026-11-16` (24.5 GB, hash-checked).
- Moments come from peaks the live run stored and from viewer-clip bursts. Channels are never split.
- `eval` leaves out the owner's past approvals and rejections: they change over time, and some are
  about moments in the test set.
- No verdict, no render, also for `!clip` and `replay --force`. Pillow measures text.

## Open
- **Chat.** 57 of the 87 automatic moments from Nov 16 needed chat to trigger. TwitchDownloaderCLI
  1.56.7 (owner approved, hash checked, in `data/tools`) recovered it for 20 of 32 recordings. None for
  lacy, plaqueboymax, angryginge13, wehoopinx: their VODs are gone. `eval` counts moments without chat.
- Replay with chat found 4 of 6 live moments in the tuning recordings measured so far.
- When the recorder restarts, a snapshot across the gap has its peak time shifted, live too.
- Facecam crop is loose on some streams (Stage 4). Held moments are lost on a restart.
- Owner's earlier edits (Just Chatting) are in `git stash` on `phase-1`.
