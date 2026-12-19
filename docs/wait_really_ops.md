# Wait Really operations

Brian, Nov 22 2026: run Wait Really autonomously. Check in every few days, read the analytics and the
comments, change what does not work, use real clips of the actual subject, and run it smart. This file
is the playbook each check-in follows, and its State section is the memory between check-ins.

Tracking doc (Brian reads this one): https://claude.ai/artifact/CC24TL1iYqEHPbuKrj1ewX
(Claude Docs doc 5a9e5c15-5e62-424e-be8e-d5a8d7f8b34e; read it before an edit, it has Round 1 and
Round 2 sections with checkpoint rows).

## Goal and scorecard

- Goal: more people reached per short. Breakouts (10k+ views) are what grow the channel.
- Main number: the median same-age ratio from `scripts/wait_really_checkin.py`, new shorts against the
  "old normal" cohort (Sep 15 to Oct 14). Raw totals mislead because shorts of different ages are mixed.
- Also watch: hook rate (engaged views / views; Analytics lags 2 days), breakouts per week, and
  repeated viewer comments.

## What is live

- Round 2 since Nov 19 2026 00:13 ET (commit 306f18c, deploy 4c0631ec): synced cuts every 2 to 3.6 s,
  slow zoom on every clip, music with ducking and SFX, highlighted word captions, the scoreboard feeds
  topic choice, rotation animal / history / science, 3 a day at 10:00, 15:00 and 20:00 ET.
- Real clips (money shots): see State. Code: `prolific/shorts/services/money_shot.py`. Each pick is
  searched on YouTube, vetted through the Data API (CC license confirmed, `licensedContent` skipped,
  re-upload and agency text skipped), downloaded through `YTDLP_PROXY`, checked by a vision model, and
  cut to portrait. Credits go in the description under "Footage credits:".

## Rules

- One change at a time. A change gets 9 shorts (3 days) before it is judged, because the topic swings
  a single short far more than any edit does.
- Judge with same-age ratios from the check-in script. Keep a change at 1.0x or better against the
  version before it, roll it back below 0.8x, and give it 3 more days in between.
- Deploy only under the deploy skill: pipeline idle, never within 10 minutes of 10:00, 15:00 or
  20:00 ET. Commit only the files you changed, never `git add -A` (other sessions keep uncommitted
  work in this repo).
- Never delete, hide or edit a published short. Comments are read only for Claude: never reply, like or
  pin (the pipeline's own reply bot answers comments every 2 hours).
- Viewer feedback (Brian, Nov 23): one viewer is enough. Log every specific, reasonable request or
  complaint in "Viewer requests" below with the action taken, and act on it when it fits the goal. Skip
  only requests that are off topic or would replace the whole approach, and write down why.
- Spend: the proxy is pay as you go. Any new cost over $20 a month needs Brian's OK.
- Copyright kill switch: at the first claim, strike, takedown, region block or copyright email, set
  `SHORTS_MONEY_SHOT_ENABLED=false` on Railway, log it here and push Brian. Wait Really and Ask Grim
  share Brian's Google account, so 3 strikes in 90 days could end both channels.
- Fair-use test (Brian, Nov 22: competitors show the actual footage and he is "willing to test it"):
  up to 4 real clips per short, at most 2 of them fair use, never the same fair-use source channel twice
  in 30 days (/app/data/money_shot_sources.json), never a Content ID partner video
  (`licensedContent`), an agency, a network, a re-poster or another creator's watermark. Every source is
  credited in the description. The kill switch above applies at the first claim, strike or email.

## Experiment backlog (top first)

1. Real clips with the fair-use test (CC only from 14:14 ET Nov 22, fair use from the 20:00 ET run).
   Readout after 9 shorts: compare with and without real clips (the check-in script splits them).
2. Competitor check, Nov 22: the top Shorts on our own topics show the real subject in almost every
   frame (jacana dad 3.5M views, stop signs 4.1M, Britney pirates 330k). Ours on the same topics got
   1.0k to 1.4k. Real footage for most of the runtime is the gap to close.
3. Subject accuracy: check that stock clips show the named animal; else use real photos of the exact
   species (Wikimedia Commons, iNaturalist). Viewer ask Nov 22: "Please show the actual animal".
4. Double down on winners: STARTED Dec 2 (food category, continuations off); Dec 13: science's slot went
   to food. The scoreboard already steers topics. On each full review, look at the top 5
   and bottom 5 by same-age ratio and move the rotation toward the winners. So far: weird food and
   everyday-object origins won (blue raspberry 23.7k, stop signs 1.3k), word origins lost (buck, 87).
5. Fact check on the hook claim: BUILT Nov 25 after two viewer corrections (blue raspberry origin,
   white chocolate "zero chocolate components").
6. People topics: the vision check accepted an Einstein lookalike from a Movember ad as "Einstein
   writing on a chalkboard" (Nov 23). For a real person, reject actors, costumes, statues and lookalikes.
7. "Part 2" labels: JUDGED Nov 28. Part 2 shorts 1.17x the old normal (n=10) against 1.38x for the
   rest (n=16), and 5 of the last 6 were Part 2. Titles now stand alone (topics may still be follow-ups).
8. Subscribers: the channel turns few viewers into subscribers (blue raspberry: 24.5k views, 6
   subscribers). Ideas to test later: a one-line spoken follow line at the end, a pinned comment that
   names the next short. Dec 16: deferred. The script prompt forbids subscribe lines, and a follow
   line at the end breaks the loop that Shorts reward; revisit when reach is back above 1.0x.
9. Slot test (Dec 5 read): Round 2 medians 10:00 ET 1.34x (n=16), 15:00 1.10x, 20:00 1.07x; the old
   baseline had 20:00 best (892) and 10:00 second (712). The signal is not stable, so the slots stay.
   Earlier note: Ask Grim found its 7 PM ET short beat noon on 5 of 6 days. Compare our 10 / 15 / 20
   slots on same-age ratio before you move them.
10. Claims true as stated: JUDGED Dec 19, kept (median 1.22x against 0.76x before; 0 of 8 final
    hooks hedged). Started Dec 16 (see State). Hedged hooks ran at a median 0.40x the old
    normal (n=6) against about 1.1x for the rest, and none was in the top third. The fact check makes
    the hedge when the topic step picks a myth. Judge on Dec 19 by the same-age median and by the share
    of final hooks with a hedge word (Round 2: 6 of 75).
11. Food secret truths over origin stories: STARTED Dec 19 (see State). Food shorts about what a
    familiar food really is or what is in it (wasabi, Froot Loops, gummy bears, strawberry yogurt,
    Fig Newtons, white chocolate, blue raspberry) ran at a median 2.2x (n=7) against 1.09x for
    invention and origin stories (n=6). Judge on Dec 22 with the food shorts since 10:00 Dec 20.

## The check-in job

Cron `17 11 * * *` in this session (local time, Pacific since Nov 1). The scheduler offset makes it
fire at about 11:47 AM PT, 2:47 PM ET, after the 10 AM ET short has had almost 5 hours. Session jobs expire after 7 days and only fire while this
Claude session is open and the Mac is awake. If the session restarts, Brian says "resume the Wait
Really check-ins" and Claude re-creates the job with this prompt:

> Wait Really check-in (daily, set up Nov 22 2026). Work in ~/repos/Prolific. Read
> docs/wait_really_ops.md first (Rules, State, Pending). The Mac may have been asleep: do what is due,
> then stop.
> 1. Run `.venv/bin/python scripts/wait_really_checkin.py`. It prints pipeline health, same-age views,
>    hook rate, real-clip use, video status problems and new comments.
> 2. Pipeline: if fewer shorts were published than slots expected, read the Railway logs for the
>    missed slot (deploy skill) and fix the cause, under the deploy rules.
> 3. Copyright: if the script lists a status problem, or Gmail has a YouTube copyright email about
>    Wait Really, apply the kill switch in Rules at once.
> 4. Real clips: from the Railway logs since the last check-in, count `money-shot USED` lines against
>    the shorts made, and note the proxy traffic used (State has the provider).
> 5. Comments: log every specific, reasonable request or complaint, even from one viewer, in the
>    "Viewer requests" table with the action taken, and act on it when it fits the goal. Read only.
> 6. Full review when the last one is 3 or more days old: judge the current experiment by the Rules,
>    start the next backlog item if it is judged, add a line to the Results log, and fill any due
>    checkpoint row in the tracking doc.
> 7. Update State. Push Brian only for a breakout (10k+ views within 48 hours), a broken pipeline you
>    cannot fix, a copyright problem, or a decision that is his. Otherwise answer in one line.
> 8. If State says this job is 6 or more days old, re-create it (CronList, CronDelete, then CronCreate
>    with the same cron and this prompt) and update the date in State.

## State (each check-in updates this)

- Check-in job: 27c01a7c, created Dec 17 2026 at about 11:50 AM PT (replaced 353a991a). Re-create it on
  Dec 23.
- One-shots: none open (6059470d ran Nov 22 20:23 ET; 4d2ae36a was cancelled after the 15:00 short was
  checked at once, before the redeploy reset the logs).
- Last check-in: Dec 19 14:47 ET (90 of 91 slots; the miss is the Dec 15 10:00 outage; no status
  problem, no copyright email). Last full review: Dec 19. Next full review: Dec 22.
- Topic truth rule live since 15:11 ET Dec 16 (commit fb30a56): the brainstorm and select prompts
  reject claims that need 'may', 'often', 'a theory suggests' or 'once thought', and the drug example
  (banned by the topic guard) is gone. First short with it: 20:00 Dec 16. Judged Dec 19: kept.
- Title guard and food steer live since 15:15 ET Dec 19 (commit 14b9b9d): a title that uses a topic
  guard word is written again once, 'remedy' joins the guard, and the food description asks for the
  secret truth about a familiar food over invention and origin stories. First food short with it:
  10:00 Dec 20. Judge on Dec 22.
- Failed runs retry once after 10 minutes when nothing was published (SHORTS_RETRY_MINUTES, commit
  fe8f593, live 15:10 ET Dec 15).
- Species check, live since 15:04 ET Dec 10 (commit 7a4f28a), first short 20:00 Dec 10: stock shots that name the short's animal must show
  it (vision check on up to 4 Pexels thumbnails); if none does, the shot uses a photo of the animal
  (no Pexels topic or Pixabay fallback for those shots). The animal comes from an LLM call on the topic.
  Judged Dec 13: kept. Since 15:11 ET Dec 14 (commit 10552d0) a close relative with the same common
  name counts (any penguin for an Adelie penguin short); the exact-species question had rejected every
  penguin clip. First animal short with it: 20:00 Dec 15 (the failed 10:00 run moved the rotation
  one slot).
- Topic guard live since 15:07 ET Dec 9 (commits 8cb1a45, 3a6fece): candidates with health, danger or
  space words (also "meds", "kill you") are rejected before the duplicate gates (banned_topic_reason
  in topic_dedup.py). The 15:00 Dec 9 grapefruit-and-meds short was picked just before it; expect
  low reach there.
- Topic rotation from the 10:00 ET Dec 15 run: animal 3, food 3, history 1 of every 7 (science's slot
  went to food). Live since 15:11 ET Dec 13 (commit 7c68a8c), confirmed in the container. Same commit:
  the cluster gate ignores 'food-science' (it blocked most food candidates; first food slot with the
  fix is 10:00 Dec 14), the food prompt lost its ketchup-medicine example, and titles follow the
  fact-checked script when the topic line overstates. Judged Dec 16: kept. Before: animal 3, food 2, history 1, science 1
  from the 20:00 ET Dec 2 run (commit e79afa9). Continuations off since Dec 2.
- Proxy balance: 1.73 GB on Nov 28 (about 490 MB a day, about $15 a month). Under 1 GB about Nov 30,
  empty about Dec 2. Brian did not remember the account on Nov 28 (two login-code emails surprised
  him), so ASK HIM before the next top-up; if he says no, set SHORTS_MONEY_SHOT_ENABLED=false. The dashboard asks for an emailed 6-digit code at login; read it in Gmail
  ("Access code" from DataImpulse).
- Titles: no "Part 2" and a truth rule, live since 15:06 ET Nov 28 (commit 9c3ed8f), first short 20:00 ET.
- Fact check (backlog 5, two viewer corrections): every curiosity script is checked against a web
  search after it is written; wrong or overstated sentences are fixed (log lines "Fact check fix").
  Live since 15:08 ET Nov 25 (commit 4016ebf), first short 20:00 ET Nov 25.
- Fair-use source log (/app/data/money_shot_sources.json): Movember (UCuISjZcTmzLbBQ6OEAoUSqA) since
  Nov 23 10:07 ET.
- Experiment under test: Round 2 (since Nov 19 00:13 ET) plus real clips: CC only from Nov 22 14:14 ET
  (commit c4f53b7), fair-use test from Nov 22 15:04 ET (commit 3b194cc). Candidate order fix live from
  Nov 22 20:25 ET (commit 1d45ee5): CC and fair use alternate, the first event clip wins.
  Nov 23 22:16 ET (commits 05aab81, e15efae), first short 10:00 ET Nov 24: picks read the words spoken
  during each shot and rank action scenes first; both queries are searched for the event; medium
  videos are searched through their storyboard thumbnails and only the needed seconds are pulled;
  search runs through yt-dlp (0 API units); the riser sound is gone (Brian: "rocket ship" sound).
  SHORTS_MONEY_SHOT_MAX_PER_VIDEO=5.
  Nov 24 15:24 ET (commits eb66297, bc9ead0), first short 20:00 ET Nov 24: subject pool (stock shots
  that name the subject get a window cut from the real-clip sources, rotated, at most 3 uses per
  source), explainer-title filter, competitor explainers count as re-posts, public domain archives
  accepted, non-CC stock footage sellers skipped. A run now takes about 15 minutes.
- API quota: Wait Really, Ask Grim and Slumber use ONE Google Cloud project (same OAuth client), so
  every Data API search (100 units) competes with Ask Grim's uploads. Never add search.list calls; the
  money-shot search only falls back to it when yt-dlp search fails 3 times.
- REAL CLIPS OFF since 15:18 ET Nov 30 (commit 83e7395, confirmed in the container; the last short
  with real clips is MeeIXCMptvQ, African wild dogs, 15:00 Nov 30). Rules: below 0.8x, see the Results
  log. Turn back on with SHORTS_MONEY_SHOT_ENABLED=true (needs proxy credit).
- Railway variables: SHORTS_MONEY_SHOT_ENABLED=false (was true), SHORTS_MONEY_SHOT_LICENSE=fair_use,
  SHORTS_MONEY_SHOT_MAX_PER_VIDEO=4 (max fair use 2 per short is the code default), YTDLP_PROXY
  (template with a `{port}` slot; the value holds the proxy login, never print it).
- Proxy: DataImpulse residential, plan "Wait Really real clips", $5 for 5 GB bought Nov 22 (invoice
  in_1UefnsAWZZJCgSrYQn7Td34n, Chase Sapphire 4733 through Stripe Link). Traffic never expires. Login in
  ~/.claude/secrets/passwords.txt under "DataImpulse". US exit IPs (`__cr.us` on the login), sticky
  ports 10000 to 20000. Nov 23 dry run with 5 picks and long videos: about 125 MB per short, so about
  11 GB (about $11) a month. Auto-recharge is OFF: top up by hand when under 1 GB (expected near Dec 1),
  and tell Brian.

## Viewer requests (newest first)

| Date | Viewer | Short | Request | Action | Status |
| --- | --- | --- | --- | --- | --- |
| Dec 18 | @JovialDavidMike | Knights fought giant snails (Dec 17 15:00) | "If the snails really were a dig at the Lombards, the artists were braver than the knights they drew..." | Skipped: an engaged comment, not a request or a correction. | No action |
| Dec 17 | @mooooo0-v5e | Goats ask for help with their eyes (Dec 17 10:00) | "My goat you bought me a goat thank you" | Skipped: a joke, not a request. | No action |
| Dec 7 | @Lady_Ow_of_the_Undead | Rats' favor economy (Dec 6 20:00) | "That wasn't a rat in the beginning" | Right: with real clips off, stock showed the wrong animal again (third viewer on this). Species check built Dec 10: for "rat grooming" Pexels offered a man combing his hair, two cats and a woman combing her hair; those are now rejected and a rat photo is used. | Done, watch |
| Dec 7 | @Cool78250 | Color orange | "well oranges are tangerine and tangerines are orange" | Skipped: a joke, not a request. | No action |
| Dec 5 | @Greedy_dandy | Goats (dkcvKddiR4g) | "Cats do the same thing too.. not just dogs.." | Skipped: an added fact, not a request or a correction. | No action |
| Dec 4 | @ludwigthedragon8645 | Floating rock (Dec 3 15:00) | "Not rare" (rude, but right: the short called pumice a rare rock) | The fact check now treats "rare" as a claim that needs a source. | Done, watch |
| Dec 3 | @mfsharkey | King Tut's space-metal dagger (Dec 3 10:00) | "Would be cool if it actually showed the dagger... Youtube needs to ban this AI slop." | Same ask as the jacana viewer: show the real object. Real clips are off (0.8x rule, no top-up answer). Within the same dip, clips were view-neutral (0.56x with, 0.53x without), so asked Brian again on Dec 3 to top up and turn them back on. | Waiting on Brian |
| Nov 27 | @dr.chemical8231 | Wombat cubes (CnlhgmEPNcI) | 'Those "sharp right angles" look pretty rounded to me' | Right. The fact check now softens vivid details the sources do not state; on this script it gave "distinct edges" and "dozens of blocks each night". Live since 15:14 ET Nov 27 (commit 3c71e4f). | Done, watch |
| Nov 26 | @MrMelichor | White chocolate (U9rjb7Binws) | "Clickbait bullshit" (title: "White Chocolate is a Lie") | The title claimed more than the script. Title rule added Nov 28: titles stay curious but never claim more than the script. | Done, watch |
| Nov 21 | @ronettviljoen9449 | Jacana dads (ZtZUPTzqfUo, Nov 19) | "Please show the actual animal in question... they just need more footage of the animal or objects" | The short showed stock of a lapwing, not a jacana. Real clips of the actual subject since Nov 22; matched to the spoken words and long videos since Nov 23; stock shots that name the animal now use real footage of it from the subject pool since Nov 24 (cow test: 8 of 15 shots real). | Done, watch |
| Nov 24 | @jonathansuber1551 | White chocolate (U9rjb7Binws) | "Zero chocolate components. Lists Cocoa butter a chocolate component." | Right: cocoa butter comes from the cocoa bean. Fact check built Nov 25; on this script it rewrote the hook to "zero cocoa solids". | Done, watch |
| Nov 22 | (comment) | Blue raspberry | The origin story is wrong: ICEE made it blue because cherry was already red | Fact check built Nov 25; on this script it replaced the made-up motive and the dates (blue raspberry dates from 1958). | Done, watch |

## Pending

- [x] Nov 24: stock shots must show the right species. Built as the subject pool (live 15:24 ET).
- [x] Nov 28: title truth rule and no "Part 2" labels (see the Results log).
- [x] Pool shots, run time and proxy traffic are checked at each check-in now.
- [x] Nov 29: check-in job re-created (88d00891); "Real clips, first read" row filled ("Behind", rev 26).
- [ ] Brian's answer on the proxy top-up (asked Nov 29, Dec 3 and Dec 9 with four clip options, no answer
  by Dec 11). Real clips are off since Nov 30 by the 0.8x rule. If he says "yes" or "yes, test", top up
  $10 and turn them back on.
- [x] Dec 3: two-week row filled ("On track", doc rev 28). Real clips within the same dip: 0.56x with
  (n=10) against 0.53x without (n=6), so view-neutral.
- [x] Dec 5: food rotation judged early (kept); confirm on Dec 8 with 12+ shorts.
- [x] Dec 9 (Dec 8 review): food rotation confirmed (kept); topic guard built after 3 near-zero shorts.
- [x] Stock species check built Dec 10; judged Dec 13 (kept).
- [x] Dec 16 review: food change judged (kept); no food pick since the fix was health or danger framed.
- [x] Dec 17: check-in job re-created (27c01a7c).
- [x] Dec 19 review: topic truth rule judged (kept).
- [x] Dec 19: titles get the topic guard check (commit 14b9b9d).
- [ ] Dec 22 review: judge backlog 11 (food secret truths, food shorts from 10:00 Dec 20).

- [x] Nov 24: blue raspberry source report (see the Results log, Nov 24).
- [x] Nov 26: Round 2 one-week row filled (doc rev 24, "On track").

## Results log (newest first)

- Dec 19 full review: 90 of 91 slots (the Dec 15 outage), no copyright problem, no viewer requests.
  Topic truth rule judged and kept: median 1.22x for its first 6 shorts with 1+ day (Doritos 1.08,
  goats 1.23, knights and snails 1.20, tonic water 0.29, basset hound 1.33, Froot Loops 1.25)
  against 0.76x for the 8 shorts before it, and 0 of 8 final hooks hedged (Round 2: 6 of 75). Ants
  1.03x at 0.8 days, Subway bread is legally cake 3.7x at 5 hours. The low one, tonic water, had a
  'malaria remedy' hook and a title with 'Medical': titles now get the guard check and 'remedy' is
  banned. Categories since Dec 13: food 1.17x (n=6), animal 0.94x (n=6), history n=2, so no
  rotation change. Within food, the secret truth about a familiar food ran at 2.2x (n=7) against
  1.09x for invention and origin stories (n=6): the food description now asks for the first kind
  (backlog 11, commit 14b9b9d, live 15:15 ET). Proxy not checked (unused while clips are off).

- Dec 18 check-in: 87 of 88 slots (no new miss), no copyright problem, one engaged viewer comment
  (logged, no request). Truth rule shorts so far: Doritos 1.08x at 1.8 days, goats 1.51x, knights and
  snails 1.53x (1 day), tonic water 0.41x (0.8 days, its title says 'Medical'), basset hound 1.35x
  at 5 hours. Wasabi reached 2.09x at 2.2 days, the best short since Dec 6.

- Dec 17 check-in: 84 of 85 slots (no new miss), no copyright problem, one viewer joke (logged).
  First shorts with the topic truth rule: Doritos began at Disneyland (20:00 Dec 16, 1.55x at 0.8
  days) and goats ask humans for help with their eyes (10:00, 3.2x at 5 hours). Neither final hook
  has a hedge word, but the fact check still cut the script's 'trash' and 'manipulate' wording. The
  goat topic repeats the Nov 21 goat short (4,736 views): the duplicate gate scored it 0.728, under
  the 0.75 reject line, so it passed with a warning. Watch whether a remake of a winner after 26
  days keeps up. Wasabi 2.1x at 1.2 days.

- Dec 16 full review: 81 of 82 slots (the Dec 15 10:00 outage), no copyright problem, no viewer
  requests. Food change judged and kept: shorts since it went live ran at a median 0.76x the old
  normal (n=5 with 1+ day: penguins 0.76, gummy bears 1.23, shrimp 1.12, Roman laundry urine 0.48,
  pretzels 0.34), against 0.38x for the 12 shorts before it. The 2 shorts still due cannot change the
  verdict. Wasabi (10:00 today) started at 792 views in 5 hours. Channel views a day: 2,506 on Dec 13,
  up from 1,161 to 1,994 on Dec 7 to 12. Hook study: winners keep more viewers past the first
  seconds (engaged share about 48% against 41% for losers, Dec 1 to 11). In Round 2 no top-third
  short opened on a hedged hook and the bottom third had four; hedged hooks ran at 0.40x (n=6). Next
  experiment, backlog 10: the topic prompts ask for claims true exactly as stated (commit fb30a56).
  Backlog 8 deferred (a follow line breaks the loop). Proxy not checked (unused while clips are off).

- Dec 15 check-in: 78 of 79 slots, no copyright problem, no viewer requests. The 10:00 run failed:
  the LLM provider (through OpenRouter) returned 502 six times in 77 seconds during topic selection,
  and the scheduler had no retry. The 11:26 and 13:41 LLM jobs ran fine. Fix: a failed run retries
  once after 10 minutes when the published count did not change (commit fe8f593, live 15:10 ET). The
  rotation moved one slot: the former science slot ran at 15:00 and picked pretzels (a topic the old
  gate blocked on Dec 13), with 12 stock clips and no photos. Gummy bears 1.50x at 1.2 days, shrimp
  1.29x at 1 day, penguins 0.74x at 1.8 days, Roman laundry urine 0.50x at 0.8 days.

- Dec 14 check-in: 76 of 76 slots, no copyright problem, no viewer requests. The first food slot
  with the cluster fix (10:00) kept 'food-science' out of the gate: only wasabi was blocked (a real
  'hidden-dangers' clash) and it picked green gummy bears, 985 views in 5 hours (3.9x). Rhubarb 1.30x
  at 1 day, cows 1.41x. Problem found: the penguin short (20:00 Dec 13) used 14 photos in 15 shots,
  because the animal check asked for the exact species and rejected every Pexels penguin clip, even
  clips the clip picker scored 1.0. Dry run on 24 Pexels thumbnails: the new question accepts 8 right
  images the old one rejected (7 penguins, a white rat) and still rejects every person, cat, dog and
  empty scene (the chimp query returned only human faces; both reject them). Live 15:11 ET.

- Dec 13 full review (the Dec 12 check-in did not run): 73 of 73 slots, no copyright problem, no
  viewer requests. Reach dipped again: channel views a day fell from 3,700 to 5,300 (Dec 2 to 6) to
  1,200 to 2,000 (Dec 7 to 10), while the engaged share held at 46 to 49%. So the shorts hold viewers
  as before, but YouTube showed them to fewer people. Shorts since Dec 7 sit near 0.3x the old normal.
  Species check kept: median 0.35x for its first 6 shorts 1+ days old, against 0.24x for the 3 shorts
  before it (all inside the dip). The chimp short used 12 photos in 15 shots; the wood rat short used
  10 in 14 and reached 127% average viewed. Categories since Dec 2: animal 1.07x (n=13), food 1.13x
  without the 3 health shorts (n=5), history 0.32x (n=5), science 0.62x (n=5). Over Round 2: science
  0.63x (n=9), food 1.33x (n=8), history about 1.0x with 2 of the top 5 shorts. Root cause of the weak
  food picks: the cluster gate read 'food-science' as a sub-theme, so each food slot hit the last food
  short inside the 3-day cooldown and only off-theme candidates passed (ketchup 'medicine', creamer
  'hidden-dangers', grapefruit 'medical'). At 15:00 today it blocked 5 of 8 food candidates and
  rhubarb 'screaming' won. Commit 7c68a8c: the gate ignores 'food-science' (a replay of today's
  candidates: 4 of the 6 blocked now pass, the 2 with a real clash stay blocked), science's slot goes
  to food, the ketchup example left the food prompt, and titles follow the fact-checked script (the
  rhubarb title kept 'Scream' after the fact check removed it). Cows (10:00 today) started fast:
  969 views in 5 hours.

- Dec 11 check-in: 67 of 67 slots, no copyright problem, no viewer requests. Median 1.12x the old
  normal (n=64); with real clips 1.11x, without 1.13x; hook rate 47.2%. The topic guard banned 4
  candidates at 10:00 (cashew "toxic", popcorn "explode", chocolate milk "medicine", crackers
  "exploding"). The species check found no Pexels clip of a wood rat for the 20:00 Dec 10 short, so
  10 of 14 shots were photos (633 views at 0.8 days, fine so far). Weak starts to judge in the Dec 12
  review: "Your Windows are Actually Frozen Puddles" 42 at 1.0 day, George Washington's teeth 129
  at 1.2 days. Grapefruit and meds (picked before the guard) 4 views at 2 days.

- Dec 10 check-in: 64 of 64 slots, no copyright problem. The topic guard works: it banned "Pigeons
  can identify breast cancer in scans"; the grapefruit-and-meds short picked just before the guard
  got 3 views in a day (creamer 7 at 1.8 days), which confirms the pattern. Species check built (see
  State). No viewer requests. Brian has not answered the clip options yet.

- Dec 9 full review (Dec 8 was missed, the Mac slept): 61 of 61 slots, no copyright problem. Rotation
  (18 shorts 1+ days old): median 1.15x the old normal, against about 0.55x in the dip before it;
  animals 1.14x, history 1.16x, food 1.13x, science 0.72x. Kept. New problem: near-zero shorts that
  the API shows as normal (public, processed, no age rating, no region limit): coffee creamer "fire
  hazard" 3 views at 0.8 days, ketchup "sold as medicine" 84 at 2.2 days, "it rains diamonds on these
  planets" 103 (space, already banned in the prompt), herring farts 139. Same pattern as the old
  horror notes (a "pimple could kill you" short got 1 view). Fix: a hard topic guard for health,
  danger and space words, and the food description now names the two failures.

- Dec 7 check-in: 55 of 55 slots, no copyright problem. Pigs did not break out (1,136 at 1.2 days).
  Rotation shorts hold: strawberry yogurt 1,906 (2.1x), tree rainstorm 1,597 (1.8x), high heels 1,139,
  rats' favors 1,035 at 0.8 days. One fair complaint: the rats short opened on another animal.

- Dec 6 check-in: 52 of 52 slots. Rotation shorts keep up: bird nest 2.06x, strawberry yogurt 1.92x,
  high heels 1.61x (1 day), sea otters 1.28x, Fig Newton 1.15x, ravens 1.12x; tree rainstorm 1,337 at
  0.8 days and pigs 1,023 at 0.2 days are fast starts (watch pigs for a 48-hour breakout). No viewer
  requests.

- Dec 5 full review: 49 of 49 slots, no copyright problem. Food rotation (since the 20:00 Dec 2 short),
  6 shorts 1+ days old: median 1.25x the old normal, against about 0.55x for the shorts in the dip
  just before it. By category: food 1.95x (strawberry yogurt) and 1.43x (Fig Newton, under 1 day);
  animals 1.99x, 1.43x, 1.07x; history 0.32x (King Tut); science 0.67x (floating rock). Kept by the
  Rules (well above 1.0x of the version before); confirm on Dec 8 with 12+ shorts, since part of the
  lift may be the channel coming back after Thanksgiving. Slots: no change (see backlog 9). Real clips
  stay off until Brian answers (asked Nov 29 and Dec 3). Proxy not checked (unused while clips are
  off). Check-in job re-created (86504f6c).

- Dec 4 check-in: 46 of 46 slots. Median 1.11x the old normal (n=43); with real clips 1.11x (n=25),
  without 1.12x (n=18), so clips are view-neutral overall too. Pirates' gold earrings 3,883 at 2 days
  (no 10k breakout). First rotation shorts: bird nest prison 1,413 at 0.8 days (2.3x), strawberry
  yogurt (first food short) 645 at 0.2 days (2.6x), King Tut dagger 198 at 1.2 days (0.28x).
  No answer from Brian on the top-up yet.

- Dec 3 check-in: 43 of 43 slots, no copyright problem. Two weeks: median 1,178 views for shorts 7+
  days old (1,009 for all 43), 73% of mature shorts over 1k, hook rate 49.9%, 1.32 subscribers per
  mature short (baseline 0.83). Real clips judged again within the same dip: 0.56x with, 0.53x
  without, so they are view-neutral; the 0.78 that triggered the rollback compared different weeks.
  A second viewer asked to see the real object (King Tut's dagger, "AI slop"). Pirates' gold earrings
  short: 2,780 views at 1 day (4.1x). Asked Brian again about the $10 top-up with this evidence.

- Dec 2 full review (Dec 1 was missed, the Mac slept): 40 of 40 slots, no copyright problem. Median
  1.12x the old normal (n=37) and falling since Nov 25 (1.46x). Channel views a day fell back from the
  Nov 21 spike to about 3,000 on Nov 25 to 28 (pre-Round 2 about 2,700), then 1,545 on Nov 29 (the
  Sunday after Thanksgiving). Shorts from Nov 28 15:00 on sit near 0.56x, with or without real clips
  (post-rollback 0.44x, 0.38x, 1.43x). Retention did not drop (average view 50 to 68%, engaged about
  50%), so this is reach, not quality, and real clips are not the cause. By topic: food 2 of the top 5
  (blue raspberry, white chocolate); the duds are a repeat (woodpecker tongue, 11 days after the
  first, through the continuation bypass), saturated viral object facts (fuel gauge arrow 388,
  supermarket floors 410, white plastic 450, Pisa 270) and word origins. Started backlog 4: food
  category 2 of 7, history and science 1 each, science told to skip viral "secret feature" facts,
  continuations off. Proxy not checked (clips are off, and its login emails confused Brian).

- Nov 30 check-in: 34 of 34 slots. Median 1.22x the old normal (n=31), hook rate 50.9% (n=26). Real
  clips 1.14x (n=21) against 1.47x without (n=10): ratio 0.78, below the 0.8x rollback line, after
  0.89, 0.86 and 0.82 on earlier days. Rolled back by the Rules: SHORTS_MONEY_SHOT_ENABLED=false from
  the deploy after the 15:00 run. Confounders remain (Thanksgiving week Nov 26 to 29, the blue
  raspberry spike in the no-clip group, Part 2 topics), so the next 9 shorts without clips give a
  cleaner read under the same rules. The Data API search fallback is now capped at 6 a day, so an
  empty proxy can never drain the quota Ask Grim's uploads share.

- Nov 29 check-in: 31 of 31 slots. Median 1.30x the old normal (n=28), hook rate 50.9% (n=24). Real
  clips 1.20x (n=18) against 1.47x without (n=10): the gap grew (0.89, 0.86, now 0.82 of the no-clip
  median). First long-video hit in production (pigeons short, Casper H.). Titles: no "Part 2" since the
  change. Real clips row filled as "Behind". Asked Brian about the proxy top-up with this data.

- Nov 28 full review: 28 of 28 slots. Median 1.33x the old normal (n=25), hook rate 51.1% (n=21)
  against 45.7%. Real clips: with 1.27x (n=15), without 1.47x (n=10); without Part 2 shorts, with 1.30x
  against 1.52x. So far real clips show no view lift, but the samples are small and confounded (the
  no-clip shorts came with the blue raspberry spike, and 8 of the 15 clip shorts are Part 2). Keep them
  (viewers asked, Brian asked), judge again on the Nov 29 row and Dec 3. Part 2 judged: 1.17x against
  1.38x, so titles no longer carry "Part 2". Title truth rule added for the clickbait comment. Runs:
  Jackson's parrot 4 event clips plus 1 pool shot (97 views at 0.8 days, weak), vampire bats 3 clips
  plus 4 pool shots. Proxy 1.73 GB.

- Nov 27 check-in: 25 of 25 slots. Median 1.33x the old normal (n=22), with real clips 1.26x (n=12),
  without 1.47x (n=10). Hook rate 52.2% (n=18) against 45.7%, rising each day. Runs: Roman statues 1
  clip, Japanese bees 4 clips plus 3 pool shots, wombat cubes 4 clips plus 4 pool shots. Fact check:
  2, 3 and 1 fixes. Two viewer complaints logged and acted on (see Viewer requests).

- Nov 26 check-in: 22 of 22 slots. Median 1.27x the old normal (n=19), with real clips 1.21x (n=9),
  without 1.47x (n=10). Confounded: the no-clip shorts came during the blue raspberry spike (channel
  23k views on Nov 21), and the later set has more "Part 2" and non-animal topics. First read row
  filled: median 1,106 views (22 shorts) against 251 and 858, 68% over 1k, hook 50.8%. Fact check
  live: 2 fixes in each of the last 2 scripts (for example "twice as hard as oak" became "roughly three
  times as hard as white oak"). Elephants 20:00: 3 event clips plus 6 pool shots.

- Nov 25 full review: 19 of 19 slots. Round 2 median 1.46x the old normal (n=16), hook rate 50.6%
  (n=11) against 45.7%: keep. Real clips: with 1.31x (n=6), without 1.47x (n=10), ratio 0.89, so by
  the Rules give it 3 more days; the current version (word matching, long videos, subject pool) only
  began with the 20:00 Nov 24 short, so judge it at the Nov 29 row. Runs since Nov 24 14:47: spiders 4
  clips (1 event, 3 subject), white chocolate 2 events, orcas 2 subject plus 3 pool shots. Next
  backlog item started: the fact check (two viewer corrections in a week).

- Nov 24 14:47 ET check-in: 16 of 16 slots, median 1.46x the old normal (n=13), hook rate 48.4% (n=9)
  against 45.7%. Real clips: with 1.43x (n=3), without 1.47x (n=10), too early. Bat bomb short (10:00):
  1 of 4 picks real (bat swarm, CC); history searches are mostly other history explainer channels
  (rejected), and the uploader check also rejected public domain archives (atomcentral,
  PublicResourceOrg). Square windows short (Nov 23 20:00) used two competitor explainers (StickQuirk,
  Break Even Math). Fixes built: explainer-title filter, competitor explainers count as re-posts, a
  public_domain_archive verdict, and the subject pool (see State).
- Nov 24, blue raspberry (vc3wJY8cd7M) from Analytics: 24,421 views, 14,114 engaged (58%), average
  36 s of 38 s (96% viewed). Day 1 4,982, day 2 16,869, day 3 2,570. Traffic: Shorts feed 97%, search
  3%. Non-subscribers 100%. US 59%, India 12%, UK 9%, Philippines 9%, Canada 6%, Australia 5%. Mobile
  60%, tablet 21%, TV 14%. Only 6 subscribers gained. Channel views Nov 21: 23,310 (baseline about
  2,700). Lesson: a near-full watch (96%) is what makes the feed push a short; the channel turns almost
  no viewers into subscribers.

- Nov 23 22:16 ET, Brian's review of the cow short (czPrmrjhyK0): at 12.4 to 17.5 s the voice says cows
  are pulled apart while a lone cow walks (query "cow running to fence"); the reunion used stock; one
  shot was "microscopic cell" stock. Causes: the picker read stock phrases, not the spoken words; it
  picked generic scenes; the real moments live in longer farm and sanctuary videos or with The Dodo
  (Content ID, skipped). Re-run of the cow script with the new code: 4 of 4 scenes real, 3 events
  (AnimalPlace reunion, mooing, herd); separation still subject only. Long-video live test: The Gentle
  Barn "Karma's Reunion" gave the cow and calf reunion for 1.5 MB.

- Nov 23 14:47 ET check-in: 13 of 13 slots. Median 1.52x the old normal (n=10), hook rate 46.8% (n=6)
  against 45.7%. Real clips since Nov 22 14:47: peppers 1 of 2 picks (CC, event), crows 4 of 4 (CC,
  subject), Einstein's eyes 2 of 4 (Empire Safe CC event, Movember fair use event: the first fair-use
  clip, and a lookalike, see backlog 6). Early views: crows 115 at 0.8 days (typical 605, weak),
  Einstein 1,144 at 0.2 days (typical 247, strong). The script flagged 3 July videos as "missing": a
  false alarm from its 400-video window (the channel has 754). They are public; the script now looks
  up each missing ID before it reports a problem.

- Nov 22 20:06 ET, first fair-use-mode short: "Crows Solve Murders: The Terrifying Truth (Part 2)"
  (SEfUhFCLAbw, 33 s). 4 of 4 picks got real crow footage, about 18.5 s of the 33 s, all CC and all
  subject only (no clip showed the "funeral" behavior). 0 fair-use clips, so no source log yet. All 4
  credited in the description; frames checked: right animal, our credit line, no other watermark, no
  black bars. Cause of no event clips: three CC tries ran before any fair-use candidate. Fixed in
  1d45ee5 (alternate CC and fair use, up to 4 tries, events first).

- Nov 22 15:03 ET, first real-clip short (CC mode, 2 picks): "Peppers Evolved Spice Specifically to
  Torture You" (YLMa60DH_Yg). 1 of 2 picks used: chickens eating hot peppers (THEBOKBOKSISTERS, CC,
  own footage), credited. "horse chewing close up" found no verified clip.

- Nov 22 15:00 ET, outlier check: without blue raspberry, Round 2's median is 1.3x the old normal
  (n=6), against 1.45x with it. Blue raspberry is 67% of all Round 2 views (23,741 of 35,337) and
  stopped at about 23.7k. Analytics data ends at Nov 19, so its traffic split is not in yet.

- Nov 22 14:14 ET, real clips live (CC only). Dry run on 4 recent scripts: 7 of 7 picks found real
  footage of the actual animal (3 showed the exact event, 4 the animal itself), about 35 MB per short.
  Guards that fired in the dry run: Content ID managed videos, re-upload text, re-post channels
  ("Daily Funny Pets", "Facts Fuel", "Clip Forge"), and another creator's watermark
  ("@THEFISHINGMUTTS" on a brand channel).

- Nov 22 13:41 ET, Round 2 day 3.5: 10 of 10 slots published. Median 1.45x the old normal and 5.23x
  Round 1 at the same age (n=7). Record breakout: blue raspberry, 23,737 views at 2.2 days. Goats
  3,972 at 1.2 days. Hook rate 48.7% vs 45.7% (n=2, early). Dud: word origin "buck", 87 views.
  Comment: "Please show the actual animal in question."
