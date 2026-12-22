# Upgrade status

**Current stage:** 0 finished, stills approved by the owner. Stage 1 not started.

## Numbers
| | Before | After |
| --- | --- | --- |
| Tests | 98 pass | 113 pass |
| Editor source on real calls | `llm` 16, `heuristic` 1 (old code, Nov 16) | `llm+frames` 5 of 5 |
| Clips rendered with the AI off | strong signals scored 75 and rendered | 0 |
| Longest hook | off both edges, x=470 | centered, at most 800 px, y=250 to 1570 |
| Clips approved / rejected / pending | 0 / 16 / 1 (old code) | not measured yet |

Cost of a call with 8 frames: about $0.0013 to $0.002.

## Decisions
- Work is based on `bd370ca`. The 17 stored clips came from older code (`c2be2a5`) that never sent
  frames, so they are not a fair baseline. No image refusal was found in the log or in real calls.
- A failed AI call is retried once with frames. With no verdict, the moment is held and retried every
  `pipeline.hold_retry_s` (60 s) until `max_job_age_minutes` (15). One Discord alert per outage.
- `!clip` and `replay --force` also need a verdict. They still skip the minimum score.
- Pillow added, to measure text with the real font file.

## Known limits
- Held moments live in memory and are lost on a restart.
- Facecam crop is loose on some streams (bigpuffer). Stage 4, finding 13.

## Before Stage 1
- Running ClipForge deletes snapshots over 24 h and clips over 14 days old. Protect the Nov 16 footage
  in `data/snapshots` and `data/clips` first if it is wanted for labels.
- Owner's earlier edits (discovery set to Just Chatting) are in `git stash` on `phase-1`.
