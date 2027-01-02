# ClipForge upgrade plan: clips worth posting

Save this file as `docs/UPGRADE_PLAN.md`. Claude Code reads the shared sections plus one stage per session, never the whole plan.

**Goal.** Send as many clips a day as possible, where every clip is one I would post. Get volume from watching more streams and missing fewer good moments. Never get it by lowering the bar. Sending nothing on a dead stream is correct.

**What I want to post.** Funny or absurd moments, rage and big reactions, drama, arguments and IRL chaos, and skill or clutch gameplay.

**Setup.** Windows 10, Ryzen 5 5600X, RTX 3060 Ti (8 GB), 56 GB RAM. Python 3.11+, DeepSeek API, Discord review. DeepSeek is the only AI service this project uses. Findings below come from commit `bd370ca`. My local copy and config may differ, so trust the local code.

---

## Rules

**How to work**
1. One stage per session. Read these Rules, the file map, the findings for the current stage, the stage itself, and `docs/UPGRADE_STATUS.md` if it exists. Skip the other stages.
2. Start each stage with a plan of 15 lines or fewer: files to touch, tests to add, risks, questions. Wait for my OK before editing.
3. Build in small steps. Write the failing test first when fixing a bug.
4. When every exit check passes, commit, update the status file, report, and stop. Do not start the next stage.
5. If a target is still missed after three honest attempts, stop and show me the numbers and two or three options.
6. Never pass a check by lowering a target, deleting or weakening a test, or changing my labels.

**Saving Claude Code tokens**
- Use the file map below instead of scanning the repo. Search first, then read only the line ranges you need.
- Send long output (tests, logs, ffmpeg) to a file and read only the tail or the matching lines.
- Run only the affected tests while building. Run the full `pytest` once at the end of the stage. It has 98 tests and can take several minutes.
- Use one subagent for a big log or file sweep, and bring back only the conclusion.

**Saving ClipForge's API tokens**
- Cache every model reply used in testing, keyed by model, prompt and images. A repeat run must cost nothing.
- State the expected cost before any batch of API calls. Ask me first if it is over $1.
- Do all free checks before any paid one.

**Safety**
- Work on the branch `quality-upgrade`, one or more commits per stage. Do not push or merge until I say so.
- Commits are authored by me only. No `Co-Authored-By` or "generated with" lines.
- Never print or commit `.env`, tokens, OAuth files or anything under `data/`.
- Never post publicly to any platform without my OK for that specific test.
- Do not add Gemini or any other AI service. Make this work with DeepSeek plus free code on my PC.
- Ask before adding a paid service, a new model download or a heavy dependency.

**End-of-stage report** (keep it short)
- Before and after numbers.
- One command I can run to see the result myself.
- What changed and why, in 3 to 5 sentences I could say in an interview.
- Anything you need from me.

**Status file.** Keep `docs/UPGRADE_STATUS.md` under 40 lines: current stage, latest numbers, decisions made, open questions.

---

## File map

| Need | File |
| --- | --- |
| Hype score, chat reactions | `clipforge/signals.py`, `detect.py` |
| Evidence gate, viewer clips | `clipforge/session.py` (`evidence`, line 296) |
| Speech cues | `clipforge/live_transcript.py` (`find_cues`, line 92), `config/speech_cues.yaml` |
| AI editor and fallback | `clipforge/pipeline/rank.py`, `clipforge/templates/rank_system.txt` |
| Moment to finished clip | `clipforge/pipeline/process.py` |
| Offline runs | `clipforge/replay.py` |
| On-screen text | `clipforge/render/captions.py` |
| Layout, facecam, crop | `clipforge/render/render.py`, `facecam.py`, `framing.py` |
| Discord review | `clipforge/approve.py` |
| Delivery, posting | `clipforge/supervisor.py` (`_deliver`, line 76), `publish.py`, `youtube.py` |
| Settings | `clipforge/config.py`, `config/settings.yaml` |

### Helper skills

Four free skills from `github.com/social-media-skills/skills`. Use one only in the stage that names it. If it is not installed, follow the plan without it.

- `instagram-reels-publishing`: Stages 0 and 4
- `youtube-publishing-and-metadata`, `tiktok-video-publishing`, `hashtag-strategy`: Stage 5

Ignore their advice to post through WoopSocial. Treat their numbers as defaults, and keep them in `settings.yaml` so they are easy to change.

---

## What is wrong now

Each item was read in the code. Items marked **tested** were also run.

| # | Finding | Where | Fixed in |
| --- | --- | --- | --- |
| 1 | **The AI editor is probably blind.** My clips' footers say `llm`, not `llm+frames`, so the model never saw the picture. One image error switches frames off until the program restarts. DeepSeek's docs say `deepseek-flash` does accept images. | `rank.py` 193, 229, 251 | 0 |
| 2 | The blind editor also breaks framing. Its "show the whole screen" choice is ignored unless the source is `llm+frames`. | `process.py` 142 | 0 |
| 3 | When the AI fails or the budget runs out, a strong signal scores 75 against a minimum of 72, so the clip is made with no judgment. **Tested.** | `rank.py` 173-183 | 0 |
| 4 | The hook sits at x=470 on a 1080-wide canvas, so it is 70 px left of center. Line wrapping is off, so a 7-word hook runs off both edges. **Tested.** In the facecam layouts it also sits at about y=147 to 233, under the top 250 px that Instagram covers. | `captions.py` 22, 97, 115, 121, 146 | 0 |
| 5 | Skipped moments leave no score or reason. Moments that fail the evidence gate are not stored at all. There is nothing to learn from. | `process.py` 202, `session.py` 361 | 1 |
| 6 | `replay` skips the evidence gate, speech cues and context, so offline tests do not test the live path. | `replay.py` 56-72 | 1 |
| 7 | The gate passes small talk. "so let's go to the store after this", said slightly loudly, passed on speech plus voice. Both signals come from the same voice, so they are not independent. **Tested.** | `session.py` 296-341 | 2 |
| 8 | Cue phrases match mid-sentence. 9 of 12 ordinary sentences triggered one, including "what the guy said was" and "clip it to the wall". **Tested.** | `live_transcript.py` 92 | 2 |
| 9 | For a stream's first six minutes the normal viewer-clip rate counts as 0, so any two viewer clips pass the gate alone. **Tested.** | `session.py` 244-260 | 2 |
| 10 | The editor returns hook, payoff and standalone ratings, but the code never uses or stores them. One self-reported score at temperature 0.7 decides. | `rank.py`, `process.py` 196 | 3 |
| 11 | Cuts are only aligned to whole words. A clip can start or end in the middle of a thought. | `process.py` `snap_to_words` | 3 |
| 12 | Crops are fixed. The facecam layout keeps the middle 47% of the screen width and the full-camera layout keeps 32%, wherever the action is. **Tested.** | `render.py` 114, 120 | 4 |
| 13 | The facecam box is guessed as about 3 times the largest face, sampled over the whole 57 s of footage instead of the final cut. | `facecam.py` 26-82 | 4 |
| 14 | Every platform gets the same caption: the title plus hashtags, with no checks. | `publish.py` | 5 |
| 15 | Uploads need an Approve tap within 45 minutes, and the buttons stop working after a restart. The YouTube upload is marked untested. There is no Instagram code. | `approve.py` 63, `youtube.py` | 6 |

---

## Stage 0: Confirm, then fix the four sure bugs

**Do**
1. Check that my local code matches the findings above. List any differences.
2. Search `data/logs/clipforge.log*` for `the model refused images` and `LLM rank failed`. Report the real error text.
3. From `data/clipforge.db`, report clips by source (`llm+frames`, `llm`, `heuristic`, found at the end of `clips.reason`), approvals, expiries and reject reasons. This is the "before" number.
4. Fix the blind editor. Handle the real cause. Never switch frames off for the whole session: retry, then hold the moment, and send one Discord alert.
5. Make the fallback fail closed. If the AI cannot judge a moment, queue it for retry until it goes stale. Do not render it.
6. Center the hook, context card and captions at x=540. Wrap to at most two lines and shrink to fit 800 px, measured with the real font file. 800 px keeps text clear of the app buttons on the right.
7. Keep all text between y=250 and y=1570, because Instagram covers roughly the top 250 px and the bottom 350 px. In the two facecam layouts, y=250 is on the streamer's face, so put the hook just below the facecam (from about y=660) and move the captions lower while it shows.

**Exit checks**
- A real API call returns `llm+frames`, and an injected image error no longer blinds later calls.
- With the AI switched off, zero clips render.
- A test measures the longest allowed hook in every layout. It is centered, inside y=250 to 1570, and does not touch the facecam or the captions.
- I have looked at one rendered still per layout.

---

## Stage 1: Record every decision and build the test set

**Do**
1. Save every candidate, including rejected ones: signals, evidence, which step dropped it, AI ratings, reason, tokens and cost.
2. Make `replay` use exactly the same gate, cues and context as live. Share the code instead of copying it.
3. Add a labeling page to the local dashboard. It plays a moment and takes one key: good, bad or skip, plus an optional reason and type (funny, rage, drama, skill).
4. Collect at least 60 moments from at least 5 streams. Mix past clips, detector peaks from VODs, and moments viewers clipped heavily. Twitch's Get Clips API gives `view_count` and `vod_offset` for finding those. Do not show me the AI's score while I label.
5. Split by stream, never by moment: about two thirds for tuning, one third held back. Do not look at the held-back set until a stage asks for it.
6. Add `clipforge eval`. It reports:
   - **Precision:** of the moments passed, how many I labeled good.
   - **Recall:** of the good moments, how many were kept.
   - Tokens and cost per candidate, and the step where each good moment was lost.

**Exit checks**
- At least 60 labels, with at least 20 good and 20 bad.
- Running `eval` twice gives identical results, and the second run costs $0.
- The baseline is written in the status file, with counts as well as percentages.

**Needs me:** about 30 minutes of labeling.

---

## Stage 2: Drop dull moments before the AI (free)

This step should be generous. Its job is to remove obvious junk without losing good moments. The AI makes the strict call later.

**Do**
1. Count a cue only when it is said as its own short reaction: a pause or punctuation on both sides. Remove cues the transcriber never writes, such as "screams".
2. Require signals from two different groups: the streamer (voice and words), the audience (chat and viewer clips), or the screen (motion). Voice plus words is one group.
3. Do not treat "clip that" as an automatic pass when it appears inside a normal sentence.
4. Until a stream has enough history, judge viewer clips against its viewer count and require at least 3.
5. Prefer reactions that last several seconds over a one-second spike.
6. Tune only on the tuning set. Put every threshold in `settings.yaml` with a comment.

**Exit checks**
- Keeps at least 90% of the good moments in the tuning set.
- Drops at least half of the bad ones, with zero API calls.
- The sentences in findings 7 and 8 are regression tests and no longer trigger.

---

## Stage 3: A judge that can see, in two steps

**Do**
1. **Triage call.** Short prompt, temperature 0, small JSON reply: what happens, type, hook, payoff, standalone, keep or drop. No titles or hashtags here.
2. **Judge call, survivors only.** More frames around the payoff. Returns the cut points, the payoff second and the proof: an exact transcript quote with its time, or a frame time and what is visible in it.
3. Check the proof in code. If the quote is not in the transcript near that time, reject the moment.
   - **Full-thought check, also in code and free.** The clip must start at the beginning of a sentence and end after one finishes, or after the reaction or play ends. Build on `sentence_starts` in `window.py`. Move the cut to the nearest good point, and reject the clip only if there isn't one.
4. Compute the final score in code from the separate ratings, with a minimum for each. A weak payoff cannot be rescued by a strong hook.
5. Write one short test per type:
   - Funny: a stranger gets the joke without context.
   - Rage: the cause is visible or audible, not just shouting.
   - Drama: both sides or the stakes are clear inside the clip.
   - Skill: the play and its result are both on screen.
   - **Stands-alone check for funny and drama clips.** Score 0 to 2 on each: the first line makes sense cold, one idea, ends clean, no reference to anything outside the clip ("like I said", "earlier"), and a sensible length. Start with a pass mark of 7 out of 10 and tune it.
6. Pick approval and rejection examples of the same type instead of the latest six of each.
7. Cut tokens:
   - Put one timestamp on each line of transcript instead of each word. In my test this took a 160-word transcript from about 960 tokens to about 264.
   - Keep the fixed instructions first so DeepSeek's cache applies.
   - Compare separate frames with one 3x3 contact sheet, and keep whichever scores better per token.

8. Tell the judge about the sound in words, since DeepSeek only gets stills and text. Measure it on my PC for free: how loud the peak is against this streamer's normal, how sudden it is, how long it lasts, and whether there are words during it or just noise.

**If the target is missed,** try these in order and report the numbers after each:
1. More frames around the payoff.
2. Better examples and thresholds, using the tuning set only.
3. A small free model that runs on my PC and labels sounds such as laughter, screaming and cheering. Ask me before downloading it, and show that it fits beside Whisper on 8 GB.

**Exit checks** (one run on the held-back set)
- At least 8 of every 10 moments passed are ones I labeled good.
- At least 7 of every 10 good moments are kept.
- Tokens per sent clip are lower than the baseline.
- Every rejection has a stored reason I can read.

---

## Stage 4: Phone framing that shows everything

**Do**
1. Find the real webcam rectangle from its fixed straight edges across frames, then confirm there is a face inside. Sample the final cut only. If unsure, use the full-screen layout.
2. Choose the crop position from where the action is: motion inside the final cut plus the judge's note on what must be visible.
3. If what matters is wider than the crop, switch to a layout that shows the whole screen. This includes two people in a Just Chatting or IRL shot.
4. Keep captions off faces and off the facecam seam. Keep the hook and captions between y=250 and y=1570, and shift the facecam crop so the face sits as far below y=250 as it can.
5. Use the cold open only when the payoff is visual and does not spoil the clip. Vary the edit so clips do not all look like one template.
6. Check every render automatically: text inside the frame, face inside the frame, nothing important cropped, no frozen or silent output.

**Exit checks**
- A fixed set of 10 real moments covers all four layouts, including two people and off-center action.
- The automatic checks pass on all 10.
- I approve a contact sheet with three stills from each.

---

## Stage 5: Captions, titles and hashtags

**Do**
1. Write packaging only for clips that passed, in one call: hook, YouTube title, Instagram caption, TikTok caption, and hashtags for each platform.
2. Check it in code: length limits, no banned phrases, 3 to 5 valid hashtags including the streamer and the game or category (Instagram allows at most 5), and no duplicates. Put the main search words in the first 40 characters of the YouTube title and the first 100 of the TikTok caption.
3. Allow only names and facts found in the transcript, stream title or config. Ask once for a rewrite if a check fails, then flag it in Discord.
4. Improve the on-screen captions: apply the names glossary, handle low-confidence words, and keep the timing tight.
5. Show all of it in the Discord post so I can edit before approving.

**Exit checks**
- Every rule has a unit test.
- I would post at least 8 of 10 sample packages unedited.

---

## Stage 6: Uploading that works

**Do**
1. Keep approvals open for 12 hours (configurable), and make the buttons work after a restart.
2. Add a posting queue: spacing between posts, a daily limit per platform, retries, no double posts, `!posts` for status, and `!pause posting` as a kill switch.
3. **YouTube.** Prove one upload end to end as private first. Move the Google consent screen out of Testing, because logins expire every 7 days there. Uploads from an unaudited project stay private, so add a Discord reminder with the Studio link until the audit passes.
4. **Instagram Reels.** Use the official publishing API with my own professional account. Upload the file directly, wait for processing, then publish.
5. **TikTok.** Send me the full-quality file and the TikTok caption, ready to post by hand. Do not build an uploader. TikTok does not approve tools that only post to their owner's accounts.
6. Build auto-posting but leave it off. It applies only above a separate, higher score.

**Exit checks**
- One real upload each to YouTube (private) and Instagram (a post or test account I approve).
- Tests cover expired login, failed upload, restart in the middle of an upload, and a double tap on Approve.
- Every failure reaches Discord with a next step.

**Needs me:** a Google Cloud project and its audit form, an Instagram professional account, and a Meta developer app. I can start these during Stage 1, since the audit depends on Google.

---

## Stage 7: Live test, then turn up the volume

**Do**
1. Run at least three live sessions of two hours or more. Report the whole funnel, from candidate to approved.
2. Turn every Approve and Reject into a new label. Re-run `eval` before any threshold change.
3. Turn on auto-posting only after I have approved at least 27 of the last 30 clips above the auto-post score. Turn it off by itself if that drops below 8 in 10.
4. Raise volume by adding streams until the GPU or the queue falls behind. Report the limit found.
5. Update the README and architecture doc so every claim matches the code.

**Exit checks**
- I approve at least 8 of 10 clips sent, across three sessions.
- No unexplained drops, crashes or missed uploads.
- The status file records clips per day, cost per clip and approval rate.
