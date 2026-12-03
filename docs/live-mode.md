# Live mode: feasibility (roadmap step 3.4)

Written 2026-12-03. Answer: **no, not as a hosted or public feature, and not built.** The fallback the roadmap
names was built instead: the Replay view can play a finished game forward as if it were live. This note is
the "why", from what steps 1.0a (the terms check) and 1.4 (the prospective log) already established. It is a
non-lawyer's reading of public terms for one hobby project, not legal advice.

## The four questions

| Question | Answer | Where it was established |
|---|---|---|
| Which source? | The CDN feed, `cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{gameId}.json`. Nothing else is live: the GitHub mirror posts whole seasons after the fact and had no 2026-27 archive on 2026-11-21. | ASSUMPTIONS.md; DECISIONS.md 57 |
| From which host? | Not a cloud host (the proxy returns 403), and not a plain request from a desktop either. The one route that works is `nba_api` on a home machine, which gets through by sending a browser's User-Agent and an nba.com Referer. | ASSUMPTIONS.md, "How this was checked"; DECISIONS.md 82 |
| At what polling interval? | A live view needs the file every 10 to 15 seconds for about two and a half hours: 600 to 900 requests a game, several thousand on a full night. The nightly log makes two requests per finished game, once a day. | this note |
| Do the terms allow it? | No, on a conservative reading. NBA.com Terms of Use, section 9, condition 6: no product or service that presents a "live, near-live, or other real-time or archived play-by-play account" of a game. The stats FAQ adds that the statistics are not offered for download. | docs/terms-check.md |

## Why each route is closed

- **A hosted service** (the roadmap's design: FastAPI polls one game, the app refetches). The feed cannot be
  reached from a host without disguising the request, and the session rules for this project say not to work
  around a refused request. If it could be reached, serving it to a public page is the thing condition 6
  names.
- **A local-only service on a home machine.** Technically possible through `nba_api`. It is still sustained,
  disguised polling of a site that signals it does not want automated access, at several hundred times the
  request rate of the nightly log, which the terms check already rated "unclear". Nothing in this repo could
  test it: the build environment may not call nba.com at all. It was not built.
- **Waiting for the mirror.** It is not live and never will be.

## What would change the answer

Written consent from NBA.com, or a licensed feed. With either, the remaining work is small and already
scoped: a poller, and the service that serves the replay contract for the game so far. The segmenter is
ready for it (next section).

## What was checked anyway: can the segmenter follow a game in progress?

Yes. This is the technical half of live mode, and it is also what makes "replay as live" honest: the
possessions it shows have to be the ones a segmenter fed the game action by action would have produced.

`python -m tendency cut-check` cuts a finished game at a random action, segments the piece, and compares
every possession that was over by the cut with the same possession from the whole game, on every column.

| Games | Cuts | Possessions over by their cut | Changed afterward | Cuts that stopped the segmenter |
|---|---|---|---|---|
| Real, 2023-24 to 2026-27 (1,549 of the 3,931 on disk) | 2,000 | 207,309 | 0 | 0 |
| Synthetic sample (135 of 224) | 200 | 20,298 | 0 | 0 |

One rule in the segmenter reads the whole game: whether the feed stamps a defensive rebound with the missed
shot's clock (the live feed does, the archives do not; ASSUMPTIONS.md 15). It moves the tempo labels by three
seconds. Early in a game there are too few rebounds to tell, so a segmenter left to work it out from a game
in progress gets it wrong: in 13 of 115 cuts that landed in live-feed games. `segment_game` now takes the
answer as a parameter (`untimed`), because a live caller knows which feed it is reading before tip-off. The
table above is with that stated. Nothing else in a possession depends on what comes after it.

Not checked: the dead-ball table and the coach-decision heads on a game in progress (the Replay view does
not show them), and the model's features, which were already tested for using only what came before a
possession (tests/test_leakage.py).

## What was built: replay as live

In the app's Replay view, "Play as live" plays the game on screen forward on a timer.

- One possession is in progress at a time. Its score, clock, situation and the model's probabilities are
  shown; its result is not. When the wait is over the result comes in, and then the next possession starts.
- Nothing after the possession in progress can be opened. Earlier possessions can be reviewed, and a button
  returns to the one in progress.
- Pace: by the game clock (each possession waits as long as it took off the clock), four times faster, or two
  seconds a possession. It can be paused, and it pauses when the page is left.
- "Guess before the model" works with it: picks made while a possession is in progress are scored when its
  result comes in.
- A running count shows the model's top pick against the baseline's on the results so far, with the number of
  possessions it rests on.
- The page says, every time, that this is a finished game and not a live one. On the public site the games
  are synthetic.

It needs no service and no new data: it is the replay file the view already had, with the future held back.
