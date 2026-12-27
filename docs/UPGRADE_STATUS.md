# Upgrade status

**Current stage:** Stage 6 (moved ahead of 4 and 5): code and tests done, **real uploads not done**.
Stage 3 closed by the owner with its **target not met**. Stage 4 not started. Stage 5: hook, title, caption and hashtags done (`pipeline/package.py`); on-screen captions not.

## Stage 6 (posting queue, YouTube, Instagram, auto-post)
- 266 tests pass, on fake accounts only. Open exit check: one real private YouTube upload and one Instagram post, each with the
  owner's OK. Needs: Google Cloud project, OAuth file, audit form; Instagram professional account, Page, Meta app.
- Auto-post is off by default. Score 85 is a guess: no clip decided so far reached it. Owner's choice: private until 27
  of the last 30 at that score were approved, private again below 8 in 10. The 1 in 8 judged without taste always ask.
- No spacing or daily limit on posts (owner's choice, 2026-12-26). A platform's own limit makes posts wait.

## Stage 3 (triage, then a judge that must prove its claim; score computed in code)
| | Passed good | Passed bad | Target |
| --- | --- | --- | --- |
| Tuning set (18 good, 30 bad) | 9 | 2 | 13 good, at most 1 in 5 bad |
| Held-back set, one run (2 good, 23 bad) | 0 | 8 | same |
- **Labels may be unreliable:** the median gap between labels was 4 s, but previews start 20 s before the moment.
- Tuning: about 20,000 tokens per passed clip (Stage 1: 34,000). Every rejection has a stored reason.
- `rank.judge_thinks` is off (owner's choice): fewer bad picks in one trial, about 4x the cost.
- **Learning from taps** (`pipeline/taste.py`): owner approved 4 of the first 10 clips watched. Hiding one clip at a
  time it keeps 3 of 4 approved, 0 of 6 rejected (built on those same 10, so optimistic). 1 in 8 moments ignores taste. Written reject reasons (`reject_note`) go to the editor too.

## Stage 2 gate (tuning set, `clipforge eval --gate-only`, $0)
Target: keep 17 of 18 good, drop 15 of 30 bad. Before: 3 and 20. **Now (`settings.yaml`): 16 and 14**, 73 AI calls an hour.
## Stage 1 baseline (tuning set, 18 good and 30 bad, `clipforge eval`)
Precision 1 of 2 (50%), recall 1 of 18 (6%), $0.0018 per judged candidate. Good moments lost at: detector
10, evidence gate 5, AI editor 2. 29 of 48 moments have no chat log. Second run identical, $0.
Labels: 20 good, 53 bad, 5 skipped.
## Decisions
- Nov 16 footage, log and database: verified copy in `data/archive/2026-11-16` (24.5 GB).
- No verdict, no render, also for `!clip` and `replay --force`. Pillow measures text.

## Open
- **Chat** recovered for 20 of 32 recordings with TwitchDownloaderCLI (`data/tools`, owner approved). The
  VODs of lacy, plaqueboymax, angryginge13 and wehoopinx are gone.
- When the recorder restarts, a snapshot across the gap has its peak time shifted, live too.
- Facecam crop is loose on some streams (Stage 4). Held moments are lost on a restart.
- Owner's earlier edits (Just Chatting) are in `git stash` on `phase-1`.
