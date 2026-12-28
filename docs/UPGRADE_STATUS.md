# Upgrade status

**Current stage:** Stage 5 done, samples approved by the owner on 2026-12-27. Stage 6: one real private YouTube upload done;
**Instagram not connected yet**. Stage 3 closed by the owner with its **target not met**.
## Stage 5 (captions, fillers, posts; `clipforge samples`, repeat runs $0)
- Owner would post 10 of 10 samples: 7 at first, the other 3 after fixes built on those same samples. 679 tests pass.
- Names come only from config, stream title and category (`names.py`). Words under 0.15 confidence are not captioned: a
  second listen agreed with 7 of 53. Captions under 0.5 s: 183 of 896 before, 21 of 756 now.
- Fillers are cut only where the sound dips 10 dB: 3 of 7 found in 26 videos. Whisper leaves most "um"s out.
- A words check that still fails is flagged in Discord and blocks auto-post. Not run on a live stream yet (nor is Stage 4).
## Stage 4 (phone framing, `clipforge framing`, repeat runs $0)
- 10 of 10 real moments pass the automatic checks. Webcam on top: 0 of 5 before, 5 of 5 now. Unsure means the whole screen.
- One AI note per passed clip (`pipeline/look.py`, about $0.0004) places the crop; the judge is unchanged.
## Stage 6 (posting queue, YouTube, Instagram, auto-post)
- YouTube: clip 34 uploaded as private through the queue on 2026-12-27. The Google app is still in Testing, so the login
  expires every 7 days; publishing it needs a public home page and privacy policy (no audit form: Google dropped that rule).
- Open exit check: one Instagram post, with the owner's OK. Needs: Instagram professional account, Page, Meta app.
- Auto-post is off by default. Score 85 is a guess: no clip decided so far reached it. Owner's choice: private until 27
  of the last 30 at that score were approved, private again below 8 in 10. The 1 in 8 judged without taste always ask.
- No spacing or daily limit on posts (owner's choice, 2026-12-26). A platform's own limit makes posts wait.
## Stage 3 (triage, then a judge that must prove its claim; score computed in code)
| | Passed good | Passed bad | Target |
| --- | --- | --- | --- |
| Tuning set (18 good, 30 bad) | 9 | 2 | 13 good, at most 1 in 5 bad |
| Held-back set, one run (2 good, 23 bad) | 0 | 8 | same |
- **Labels may be unreliable:** the median gap between labels was 4 s, but previews start 20 s before the moment.
- `rank.judge_thinks` is off (owner's choice): about 4x the cost. About 20,000 tokens per passed clip (Stage 1: 34,000).
- **Learning from taps** (`pipeline/taste.py`): owner approved 4 of the first 10 clips watched. Hiding one clip at a
  time it keeps 3 of 4 approved, 0 of 6 rejected (built on those same 10, so optimistic). 1 in 8 moments ignores taste. Written reject reasons (`reject_note`) go to the editor too.
## Stage 2 gate (tuning set, `clipforge eval --gate-only`, $0)
Target: keep 17 of 18 good, drop 15 of 30 bad. Before: 3 and 20. **Now (`settings.yaml`): 16 and 14**, 73 AI calls an hour.
## Stage 1 baseline (tuning set, 18 good and 30 bad, `clipforge eval`)
Precision 1 of 2, recall 1 of 18, $0.0018 per judged candidate. Good moments lost at: detector 10, gate 5, editor 2.
## Decisions
- Nov 16 footage, log and database: verified copy in `data/archive/2026-11-16` (24.5 GB).
- No verdict, no render, also for `!clip` and `replay --force`. Pillow measures text.
## Open
- **Chat** recovered for 20 of 32 recordings (TwitchDownloaderCLI). Lacy, plaqueboymax, angryginge13, wehoopinx: VODs gone.
- When the recorder restarts, a snapshot across the gap has its peak time shifted, live too. Held moments are lost.
- Owner's earlier edits (Just Chatting) are in `git stash` on `phase-1`.
