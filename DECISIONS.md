# Decisions made during the MVP build (2026-11-16)

Each was made without asking, per the build instructions. Reverse any of them freely.

## Contract
1. **Six schemas, one manifest as the entry point**: manifest, teams, team_report, games, replay, scorecard.
   Contract version 1.0 is a `const`; the app refuses anything else.
2. **Schemas are limited to a small keyword subset** so the app can validate with a ~60-line validator and no
   dependency. A test fails if a schema uses anything outside the subset.
3. **`data_kind` (`synthetic` / `real`) is required on every file.** The pipeline derives it from a marker in the
   raw files and refuses a raw folder that mixes both.
4. **Replays are exported only for held-out games**, so the app can never show an in-sample prediction.
5. **`additionalProperties: false` everywhere.** Adding a field is a deliberate contract change.

## Possessions
6. **Labels come from the event that ends the possession.** After an offensive rebound the earlier shot is
   forgotten for labeling; `n_off_reb` records the extra chances.
7. **And-one is one possession ending in a shot**, finisher = shooter, the free throw's point included.
8. **Technical free throws never start, end or relabel a possession**; their points are stored separately so
   possession points still reconcile with the final score.
9. **End-of-period heaves are excluded from every head**, not only shot family. A heave is the clock's choice,
   not a tendency. They stay in the table with `shot_family = "heave"`.
10. **Possessions cut off by the horn end as `period_end`** and are excluded from modeling.
11. **Context is snapshotted just before the deciding event** (the shot, the turnover, or the foul that sends
    someone to the line), so lineups reflect mid-possession substitutions and nothing after the event.
12. **Unexplained changes of possession are kept as `ending_type = "unknown"` and counted**, never dropped
    silently. More than 20% unsegmentable games aborts the run.
13. **`foul_drawn` finisher is the fouled player** (`foulDrawnPersonId`), falling back to the free-throw shooter.

## Heads, baselines, models
14. **Shot family is conditional on the possession ending in a shot** (five classes), not a seven-class head.
    Cleaner to explain and to calibrate.
15. **Finisher is modeled per candidate** (five rows per possession, binary LightGBM, renormalised across the
    five). Team turnovers have no finisher and are excluded from that head.
16. **Baselines are shrunk**: season-to-date counts plus half-weight earlier seasons, pulled toward the league
    (teams, 200 pseudo-possessions) or toward one in five (player usage, 100). First games get a uniform prior.
    The brief says "season usage shares"; unshrunk shares are undefined in week one.
17. **LightGBM starts from the baseline's log-odds** (`init_score`), so it learns corrections to the baseline.
18. **Splits**: last season held out whole; latest 20% of earlier games held out; latest 15% of the remainder is
    used only for early stopping. All by game. Single-season data reports the season split as unavailable.
19. **Intervals are a 1,000-draw bootstrap over whole games.** Verdict is "model ahead" or "baseline ahead" only
    when the 95% interval of the difference excludes zero; otherwise "no clear difference".
20. **No opponent or defender features.** Defense proxies are out of scope, and keeping them out avoids implying
    coverage knowledge.
21. **No hyperparameter search.** One fixed, conservative parameter set.

## Tendencies (team report)
22. **Empirical-Bayes beta-binomial shrinkage, labeled "simple shrinkage estimate"** with `final: false`.
23. **Situational rows measure the team-by-situation interaction**: observed rate versus the team's overall rate
    shifted by the league-wide situation effect (logit scale). Otherwise a three-heavy team shows up under every
    situation. "All possessions" rows compare with the league.
24. **Player rows** compare a player's share of finishes in a situation with his own overall share; fixed prior
    strength of 60. Not adjusted for teammates on the floor (stated in the app).
25. **Ranking is by the interval bound nearest zero, either direction** (`rank_score`), so strong negative
    tendencies rank alongside positive ones.
26. **90% intervals treat the baseline as fixed and are not multiplicity-adjusted.** The app says how many
    candidates the top ten came from and how many would clear zero by chance.
27. Minimum 25 possessions per row; top 10 per team.

## Replay uncertainty
28. **Each probability is shown with its held-out calibration band** ("30-40% calls hit 34%, n 8,441") instead of
    a per-prediction interval, which gradient boosting does not give honestly.
29. **Guess mode scores top-pick hits** for you, the model and the baseline on the same possessions, always with
    the count, and says a few dozen possessions cannot separate them.

## App
30. **No framework, no build step**: one HTML file, one stylesheet, two ES modules. Nothing to maintain.
31. **Visual identity: a coach's dry-erase clipboard.** White board, blue marker for the model, pencil grey for
    the baseline, green for what happened, yellow floor tape for the synthetic banner; the half-court zone map
    is the signature element. Type: Big Shoulders Display (Chicago's civic typeface) and Archivo.
32. **Routes are plain hashes** (`#method`, `#team`, `#replay`, `#scorecard`).
33. **Service worker**: shell cache-first, data network-first, so a fresh export shows on the next load.

## Dependencies beyond the listed stack
- `pandas`, `numpy`, `pyarrow`: dataframes and Parquet I/O around DuckDB and LightGBM.
- `scipy`: beta quantiles for tendency intervals (already a LightGBM dependency).
- `requests`: HTTP for ingest.
- `jsonschema`: validates exports against the contract.

## Added after the real-data run (2026-11-16, same day)
34. **History comes from `shufinskiy/nba_data`** (`python -m tendency bulk`), a source the brief already lists.
    cdn.nba.com refused both the cloud host and a plain desktop browser request; I did not spoof headers to get
    past it. The archive is the same feed, so the possession code is unchanged.
35. **The bulk path derives a stand-in boxscore** (home/away, tip time, starters) from play-by-play and marks it
    `_derived`.
36. **Retained-possession free throws** (flagrant, clear-path, transition take, away-from-play) add points to
    the possession without ending it.
37. **`heave` actions (2025-26 onward) are team misses excluded from every head**, consistent with decision 9.
38. **`after_timeout`, lineups, fouls and penalty are all read at the deciding event**, never later. This closed
    a real leak in `after_timeout`.
39. **Team reports use the latest season only.** Three seasons of one franchise are several different teams.
    Models and baselines still use every season.
40. **Candidate features use integer keys and float32** so three seasons fit in about 4 GB.
41. **Real exports are not committed.** `data/` is gitignored and the repo ships the synthetic sample, until
    NBA.com's terms have been read.

## Housekeeping
- The workspace held a few files from an earlier interrupted start (a `pipeline/tendency_board` skeleton and an
  older schema). I removed them and built on one layout.

## Phase 1 finish (2026-11-16/17 session)

### Step 1.1, CI
42. **One workflow, one job, Python 3.12 and Node 22.** Runs pytest, the synthetic pipeline into `/tmp`, and both
    contract validators on the fresh export. No matrix: one supported interpreter is enough for a solo project.
43. **CI also validates the bundled `app/data`.** A contract change that forgets to regenerate the sample the
    deployed app serves fails the build instead of failing in the browser.
44. **No real data in CI.** The real path needs a 60 MB download and 4 GB of RAM; it stays a local check.

### Step 1.2, hand-check tool and what it found
45. **`inspect` lays raw actions under possessions by the first and last `actionNumber` each row consumed.** No
    second pass over the game; what is printed is exactly what the segmenter saw. Actions between possessions
    are marked `~`. Exit code 2 if points do not reconcile, so it can be scripted.
46. **"Odd" means**: and-one, heave, retained free throw, technical points, lineup not five-a-side, unexplained
    ending, horn, or two or more offensive rebounds.
47. **A free throw with a keep-the-ball descriptor is never an and-one, except away-from-play after a made
    basket.** Flagrant, clear-path and take fouls: the basket ends its possession and the free throws open the
    next for the same team. Away-from-play after a basket: and-one by a teammate, possession ends. Two-shot
    away-from-play: ordinary trip. Rule set by counting who had the ball next in 3,690 games (ASSUMPTIONS.md).
48. **Rebounds never stop the and-one look-ahead.** Before a second shot there is nothing to rebound but a
    free throw, so a rebound seen there is the dead-ball one after a technical.
49. **A `personId` with no player name is not a player** (bulk path): not on the roster, never a starter.
50. **Debatable segmentation cases were listed, not changed** (ASSUMPTIONS.md, "Debatable"). Each moves a few
    possessions a season; none moves a scorecard number at the precision shown.

### Step 1.3, real names
51. **Team city and nickname come from a static 30-row table keyed by team id** (`tendency/teams.py`), built from
    the mirror's matchups archives and checked against the team ids in all 3,690 games on disk. Not from memory.
    The tricode still comes from each game's own feed, so a rebrand shows the tricode of the day.
52. **Full player names come from the mirror's matchups archives** (`first_name`, `family_name` per `person_id`,
    about 4 MB a season, 2017-18 onward). They cover all 802 players in the three seasons; the shot-detail archive
    would miss anyone who never took a shot. Keyed by person id alone, so a traded player has one name.
53. **Names are optional.** If the archive cannot be fetched the run carries on with "J. Tatum" and says so once.
    `--no-full-names` skips it. Cached in `data/real/bulk/player_names.json`.
54. **Derived boxscores carry a version.** `bulk` rewrites one made by an older version (or without names when
    names are now available) and leaves the play-by-play beside it alone. No need to delete `data/real/raw`.
55. **No contract change.** `teams.json` already carried `name` and player `name` as free strings.
56. **Spelling follows the source.** The matchups archive has "Nikola Jokić" where the feed's short form has
    "N. Jokic"; nine players differ only by diacritics. The full name wins.

### Step 1.4, prospective prediction log (design, written before the code)

**The claim, exactly.** "The model and everything it was allowed to know were fixed before the game." Proof is a
file committed before tip-off that names the frozen model by hash. It is not "these per-possession numbers were
published before the game": score, fouls and the five on the floor do not exist before tip-off.

57. **Source for 2026-27 games: wait for the mirror, and replay 2025-26 as if live to test the flow.** That was
    the default given for this session. The mirror has no `cdnnba_2026` archive as of 2026-11-21 (it lists `wnba_cdnnba_2026`, which `bulk` used to mistake for it). A script for
    your own machine (`scripts/fetch_nba_api.py`) is written and unit-tested against a fake client but was never
    run against nba.com, and nothing in this repo calls cdn.nba.com or stats.nba.com from the cloud.
58. **Three commands.** `train --through D` freezes models on games up to D. `predict --date D` writes one file
    per game before tip-off. `score --date D` scores the frozen model on that date's games once they are final.
59. **What a pregame file holds** (`predictions/YYYY-MM-DD/<gameId>.json`, schema
    `contract/schemas/prediction_log.schema.json`): when it was written; the frozen model's id, training cut-off
    and SHA-256; the last game the inputs include; and for each team its projected five (the starters of its
    most recent game), its baseline shares, and baseline and model probabilities for all three heads in four
    fixed reference situations (opening tip; Q2 half court; after a timeout late and close; defense in the
    penalty in Q4).
60. **Reference situations are fake possessions pushed through the real feature code.** No second implementation
    of the shrinkage formulas to drift. In-game counts are not knowable pregame: they are zero at the opening
    tip (exact) and set to their pregame expectation elsewhere (team's usual possessions by that point times its
    baseline shares; the projected five assumed on the floor). The file says so in `ingame_assumption`.
61. **A game date is the US Eastern calendar date of tip-off.** UTC would split one night across two dates.
62. **Scoring uses a day-start snapshot.** Every game on date D gets pregame features from games before D only,
    not from an earlier game the same night. That is what could be known when the log was written, and it lets
    `score` recompute each team's baseline and compare it with the logged one (`inputs_max_abs_diff`). It is
    slightly stricter than the retrospective splits, which let a late game see that night's early games.
63. **`score` only accepts the model the log names.** It recomputes the SHA-256 of the model files and refuses
    on any mismatch, refuses a model whose training cut-off is not before the game date, and says so plainly
    when the model on disk was created after the log was written. Retraining over an existing model id is
    refused by `train` unless `--force`, for the same reason.
64. **Models live under `data/<root>/models/`, not in git.** A model file is trained on NBA data; only its hash
    is in the log. Keep the files: without them a log cannot be scored. LightGBM runs deterministically here,
    so the same data and versions should rebuild the same file, but that is not guaranteed across machines.
65. **`predict` refuses a date whose games are already on disk unless `--replay`**, and a replayed log is marked
    `mode: "replay"` in every file and in the scorecard. The app labels a replay as a flow test, not as
    prospective evidence. A live log written after tip-off is kept but counted as late and left out of the
    prospective numbers.
66. **Per-game sums, not per-possession rows, are what accumulates** (`predictions/scorecard_prospective.json`):
    per head, the count, summed log-loss for model and baseline, top-pick hits, and calibration-bin sums. That
    is enough to rebuild log-loss, the game-bootstrap interval and the reliability table exactly, and it holds
    no play-by-play. Re-scoring a date replaces its games; it never double counts.
67. **Each date folder also gets `SHA256SUMS`.** If the terms check says per-game files with real names should
    not be public, committing only the checksum file still timestamps the log; the files can be shown later.
    `score` verifies the checksums when the file is present.
68. **Contract 1.1: `scorecard.json` gains an optional `prospective` block**, and the manifest accepts versions
    1.0 and 1.1. An export without the block (any 1.0 export) still validates and the app shows the same
    "nothing logged yet" state as an empty block. The retrospective `splits` are untouched.
69. **The bundled synthetic sample ships with an empty prospective block.** Nothing has been logged before a
    real game, and a simulated one on the public demo would read as more than it is. The populated view is
    covered by a test that runs train, predict and score on synthetic games, and by the 2025-26 replay.
70. **`evaluate()` was split into per-game sums plus one function that turns sums into the scorecard entry**, so
    retrospective and prospective numbers come from the same arithmetic.
71. **`nba_api` is not a project dependency.** The fetch script imports it lazily and tells you to
    `pip install nba_api` on your own machine. It sends browser-like headers to reach the CDN; whether to use it
    is the terms decision in step 1.0a.
72. **`scripts/nightly.sh` commits nothing by default** (`PUBLISH=none`). `sums` commits only the checksum files,
    `full` the per-game files. What gets published is the owner's decision after the terms check.
73. **Replay of 2025-26, as built:** model frozen through 2026-03-01 (3,366 games), then 2026-03-02 to 03-15
    predicted and scored one date at a time: 14 dates, 105 games, about 4 s per `predict` and per `score`.
    Logged and recomputed baselines agree to 5e-05 (rounding). Last game's starters were 83% of the next game's.
    The replay log lives in `data/real/predictions_replay` (gitignored), never in `predictions/`.

### Step 1.0a, terms check
74. **Research only; nothing published changed.** Finding and recommendation are in `docs/terms-check.md`. The
    conservative reading of NBA.com Terms section 9 bars any public product that presents live or archived
    play-by-play, which covers a public real-data replay view, real replay files in the repo, and Phase 3 live
    mode. Code, the model scorecard and attributed, non-commercial tendency tables are the defensible set.

### Step 1.5, close-out
75. **README screenshot is the synthetic sample.** A real-data screenshot would publish real names and numbers,
    and what gets published is the owner's call after the terms check.
76. **Results moved to the top of the README with top-pick accuracy beside log-loss**, and the limits listed
    directly under them, including two the old README did not state: the tendency layer is a stand-in, and the
    shot-location baseline ignores the lineup.
77. **Method page: three sentences changed, no features.** "Ships only if it beats its baseline" now says the
    margins are small; a card states that results are retrospective until logged ahead; the lineup card says
    starters are inferred when there is no boxscore. With real data the footer adds "Statistics from NBA.com".
78. **No tag.** Draft notes are in `docs/release-notes-v0.1.0.md`.

### After the first real fetch (2026-11-21)
79. **A two-point shot logged exactly at the hoop is a rim shot whatever `area` says.** The feed labels 44% of
    them "Mid-Range". This changes 7,480 training labels, so shot-location numbers in the README were rebuilt.
80. **Coordinate rule retuned to the feed's own boundaries** (4.4 ft, y = 89.5), because for the live feed, which
    has no `area`, it is the only rule. Constants live in `cdn_fields.py`.
81. **`verify-fields` treats a missing `area` as a note when every shot has coordinates.**
82. **Any model frozen before this change should be retrained**: its shot-location labels differ. None had been
    used for a live log.
83. **A free throw's kind comes from its own markers, else from the foul that awarded it** (`free_throw_kinds`).
    Technical fouls owe one "1 of 1"; away-from-play, flagrant, clear-path and transition-take fouls owe a trip;
    double fouls owe nothing; a debt holds only at its own period and clock; marked free throws are paid first.
    Needed because the live CDN feed leaves technical and away-from-play free throws unmarked.
84. **The cached possession table is rebuilt when the segmentation code is newer than it**, not only when raw
    files are. Otherwise a `git pull` that changes the rules would leave `train`, `predict` and `score` on old rows.
85. **The model frozen before this fix stays frozen.** `through-2026-11-20` has pregame files naming it; it is
    not retrained. Its 2026-27 training rows had this defect (well under 0.1% of its training possessions).
    Scoring uses the corrected rows, so `score` will report a small baseline drift for logs written before the fix.

## Step 2.1, the partial-pooling tendency layer (2026-11-23)

All numbers below: 2025-26 split in half by date (615 games to fit, 615 to predict), with 2024-25 (drift from
2023-24) as the second check in brackets. Log-loss differences are against the stand-in, with a 95% interval
from 1,000 resamples of whole second-half games.

### What ships, and why
86. **The empirical-Bayes hierarchical logit ships and `method.final` is true.** The roadmap's rule is "the simplest
    method that wins out of sample". On team cells it does not win: log-loss 0.45614 against the stand-in's
    0.45613, difference +0.000008 (-0.000002 to +0.000018), level [2024-25: -0.000004, level]. On player cells it
    wins: 0.49470 against 0.49541, difference -0.000734 (-0.000830 to -0.000645) [2024-25: -0.000518
    (-0.000605 to -0.000429)]. It ships on the second clause of the rule: level or better on log-loss everywhere,
    better coverage where it counts (the rows a report shows, decision 91), and each stated weakness of the
    stand-in fixed (decisions 88 to 91).
87. **`final` is a constant in the code, decided on real seasons, not recomputed per export.** The bundled
    sample is simulated; a flag that flipped with a simulator seed would mean nothing. What is recomputed on
    every export is the validation table itself, verdicts included, and the app shows it.
88. **Teammates: player rows are measured against a lineup-adjusted expectation.** Strengths w are fitted so
    that P(i finishes) = w_i / (sum over the five on the floor), on the team's possessions outside the
    situation, then averaged over the lineups he played with inside it. This is where the out-of-sample gain
    is. A test builds a star who closes games with a weak bench: the stand-in reports +9.5 points, the layer +0.6.
89. **Baseline uncertainty: a situational row compares the situation with the team's OTHER possessions**, not
    all of them, so the two sides are independent and the baseline's variance adds to the deviation's exactly.
90. **Prior strength is estimated, never fixed.** Each group (one situation and outcome across teams; one
    situation across all players) has its own between-unit variance by marginal maximum likelihood.
91. **Selection: rows are ranked by the posterior probability that the deviation exceeds one percentage point
    in its own direction**, and the app prints, from those probabilities, how many of the ten shown are expected
    not to. Checked directly: for the top ten rows each method would have shown from the first half, 90%
    intervals held 71.2% for the stand-in and 77.9% for the layer as fitted, 90.5% for the layer with the drift
    term (285 rows) [2024-25: 71.7%, 75.7%, 87.9%; 280 rows]. One point is a judgment call, not a fitted number.

### Two bugs in the WIP, both of which changed the first result
92. **Player cells were missing because their keys were NaN.** Under pandas 3 a `None` outcome class in a string
    column becomes NaN, and a string joined to NaN is NaN. Keys are now built by one function (`cell_key`) for
    every method; `test_every_method_is_scored_on_the_same_cells_players_included` fails if a method lacks a cell.
93. **The WIP predicted a cell's rate as baseline plus shrunk deviation, which treats an uncertain baseline as
    exact.** That is the right posterior for the deviation (what the report shows) and the wrong one for the
    rate (what the validation scores). The rate now weighs the cell's own count against "baseline plus a typical
    deviation" by precision. `estimate()` returns both and its docstring says which is which.

### Coverage and the drift term
94. **Why 90% intervals covered about 80%: teams and players change, and nothing modeled it.** Evidence: split
    the same season by alternating games, so no time passes between the halves, and raw-rate intervals hold
    88.6% of team cells and 91.6% of player cells [88.0%, 90.8%]. Split by date and they hold 81.7% and 85.7%.
    The last point or two on team cells is possessions in one game not being independent.
95. **Drift is measured on an earlier season and added as variance on the logit scale.** For rates, per scope:
    sd 0.108 for team cells and 0.101 for player cells from 2024-25 (about 2 percentage points at a 25% rate);
    0.090 and 0.124 from 2023-24; 0.095 and 0.124 from 2025-26. It is the variance of the half-to-half change
    that binomial sampling does not explain, by maximum likelihood, around zero.
    Result on 2025-26: coverage 79.8% to 91.7% on team cells and 86.1% to 90.0% on player cells, log-loss
    0.45613 to 0.45614 and 0.49471 to 0.49470. It does not hurt log-loss and does not help it: it moves the
    predicted rate by the width of a rounding error and only widens the interval. [2024-25: 79.2% to 88.8%,
    86.4% to 93.0%.] The same term fixes the raw and stand-in intervals as well (91.3% and 91.3% on team
    cells); calibration on all cells is not what separates the methods.
96. **For the deviation a report row shows, drift is measured per kind of row, not per scope.** I was asked for
    per scope and measured both. A team's overall rates drift (sd 0.099 against the league) and its situational
    rates drift with them, so the situational DEVIATION barely moves (0.051 in 2024-25, zero in the other two
    seasons); the player deviation's drift is 0.000 to 0.075 depending on the season. One number per scope
    would widen 1,680 situational rows to cover for 240 main-effect rows. With per-kind drift the displayed
    intervals held 89.2% (team, all possessions), 91.0% (team, in a situation) and 90.5% (player) of
    second-half deviations [86.3%, 88.6%, 93.3%].
97. **A report's intervals include drift, so they describe the games to come, and the app says so.** Drift for
    a report comes from the season before the one reported, never from itself. With no earlier season there is
    no drift term and the row says that instead.
98. **Not done: a mean-reverting version** (shrink harder because the thing being estimated will move). It is
    the obvious way the drift could buy log-loss on team rows. I stopped at the term that was asked for.

### PyMC
99. **`pymc` is an optional extra (`pip install -e ".[bayes]"`), one line of justification: it is the only way
    to ask whether a full Bayesian fit predicts better than the plug-in one.** Nothing in the pipeline, the
    tests' required path or CI imports it; the one test that uses it is skipped without it.
100. **It was run and it does not ship.** Same model with exact binomial likelihoods for the cell and for the
     baseline's raw material, variance components pooled across the 56 situation-outcome groups, each team
     with its own scale for player deviations, lineup adjustment as an offset. NUTS, 4 chains, 1,000 tuning and
     1,000 kept draws, 9,512 parameters: 28 seconds on an Apple M3 Max (14 cores, 36 GB), 4 cores used, PyMC
     6.4.0. Largest r-hat 1.012, 2 divergences in 4,000 draws. Team cells: -0.000005 (-0.000013 to +0.000003),
     level. Player cells: -0.000597 (-0.000681 to -0.000517), ahead of the stand-in but behind the
     empirical-Bayes fit's -0.000734. Coverage with drift 91.6% and 89.4%. [2024-25: -0.000011 and -0.000472.]
     A sampler and a dependency for no gain, so the half-second fit ships. ADVI was not needed and not run.

### Hot hand
101. **Its own contract file and its own view, league-wide, all seasons on disk.** A row is a possession whose
     previous trip by the same team, in the same period, ended in a field-goal attempt by a player still on the
     floor. Expected share is the same lineup-adjusted strength the layer uses, fitted per team and season.
     Points are compared with that team's season average.
102. **The make-minus-miss difference is the reported number, not make against zero.** On 3,931 games: after his
     make he finishes the next possession 22.8% against 21.8% expected (+0.9 points, 0.8 to 1.1; 306,381
     possessions); after his miss 18.1% against 21.8% (-3.8, -3.9 to -3.6; 235,411). Difference +4.7 points
     (4.5 to 5.0). Points on that possession: +0.001 per possession (-0.005 to +0.007), no clear difference.
     A placebo I ran but did not export: the gap shrinks with distance (4.4, 2.8 and 1.6 points one, two and
     three trips later in 2025-26), which is what a short-lived effect looks like and not what a fixed
     matchup advantage would. It is still an association; the app says what it cannot separate.
103. **Nothing here implies a play call.** The report says "finishes the next possession more often" and states
     that play-by-play does not record who a play was run for.

### Contract, app, sample
104. **Contract 1.2.** Two new files, both optional and listed in `manifest.files` only when present:
     `tendency_validation.json` and `hot_hand.json`. Team reports gain optional `threshold`, `drift_included`
     and per-row `prob_beyond`, and two baseline kinds. Schemas stay inside the supported keyword subset. A 1.0
     or 1.1 export validates and renders: checked by serving the 1.1 export on `main` under the new app.
105. **The validation table goes on the scorecard; the team report links to it** and quotes the one number that
     is about the rows it shows.
106. **Which season is validated: the latest complete one** (at least 80% as many games as the fullest season
     on disk), with drift from the season before it. So a season in progress is never split in half.
107. **The simulator now shifts each team's habits at mid-season**, so the sample has drift to measure and
     exercises the "includes drift" wording. Every number in `app/data` changed; they were invented before too.
108. **`tendencies.py` stays** as the reference the validation scores against. It is no longer exported.
109. **Known soft spots, left as they are.** The player baseline's variance is his own count elsewhere; when
     lineups barely overlap that is too small (a hand-built world showed it; real seasons did not). A group whose
     estimated spread is zero gets intervals a fraction of a point wide; those rows rank last and are never
     shown. Drift is a half-season number applied to reports of any age.

## Step 2.2, Phase 2 labels from play-by-play (2026-11-23)

Head results below are from three seasons only (2023-24 to 2025-26, `data/real3`), the same footing as the README
table: trained on 1,968 games, held out late 2024-25 (492 games) and all of 2025-26 (1,230 games).

### Asked before building, as the step says
110. **The action-style mapping was shown to the owner before it was wired in, and the ten-style version was
     chosen** over a coarser seven and a finer twelve. It lives in `cdn_fields.ACTION_STYLE_RULES`: ordered rules
     on the words in `descriptor`, then the shot `subType`. All 50 (subType, descriptor) pairs seen in three
     seasons are pinned to their style by a test.
111. **The two heads were the owner's choice too: action style and tempo.** An "assisted or not" head was offered
     and declined: the feed credits an assist only on a make, so it would be conditional on an outcome.

### Labels
112. **A style is the scorer's description of the shot, not a play.** `cut_lob` means the shot was a cutting layup
     or an alley-oop. The names, the app copy and the docstrings all say so.
113. **Every attempt gets a style, including the 32% with no descriptor.** Two "plain" classes instead of an
     "unknown": a jump shot with no move noted is 94% threes and 97% of its makes are assisted, which is information.
114. **Creation is defined on made baskets only** (41.8% of possessions). `assister_id` is on the table; nothing
     reads it yet, so there are no passer-to-shooter rows in this step.
115. **Tempo is seconds from the start of the possession to its first shot, turnover or trip to the line.** An
     offensive rebound does not restart it. Early is 8 seconds or less, late is 16 or more (27% / 38% / 35%).
     It uses the period clock because the feed has no shot clock, and is defined only when at least 24 seconds
     were left at the start (96.4% of possessions).
116. **The live feed's rebound clocks are corrected for the tempo labels only** (ASSUMPTIONS.md 15). Games whose
     defensive rebounds share the missed shot's clock are detected one by one, and in those a possession that
     starts off a rebound is taken to begin 3 seconds later. `start_clock_s` is left alone: the frozen model was
     trained on it as the feed gives it.
117. **Fast break is the scorer's tag and nothing more.** Defined when the possession ends in a shot or at the
     line (84.6%). The sibling tags, second-chance and from-turnover, are not stored because the pipeline already
     derives both; they are used as a check instead and agree on 99.6% and 99.99% of 368,467 tagged possessions.
118. **Two-for-one is a situation plus a label.** The window (30 to 45 seconds left at the start) is known when
     the possession begins, so it is a context feature and a team-report situation. "Taken" (first action with
     27 or more left) is the outcome inside it. Thresholds are judgment calls, in `cdn_fields.py`.

### Heads
119. **The two new heads are not in the pregame log.** `models.HEADS` is still the three a frozen model carries;
     `EXTRA_HEADS` are fitted and scored by `run_models` only. The model frozen on 2026-11-20 keeps scoring, and a
     test pins the three logged heads' feature lists column by column. The app says "looking back only".
120. **Action style's baseline knows who is on the floor and how the possession started.** The first version was
     the lineup's usage-weighted style mix alone, and the model beat it by 0.0856. Before believing that I scored
     a baseline that also shifts the mix by the league's start-type effect: it recovered 85% of the gap. That is
     the same weakness the README already admits for shot location, so the tougher one became the baseline.
     Result: 1.9744 against 1.9878 on 2025-26, difference -0.0133 (-0.0141 to -0.0126); 1.9838 against 1.9977 on
     late 2024-25, -0.0139 (-0.0151 to -0.0128). Top pick right 29.9% against 29.7%. It beats its baseline and
     ships; the lift is small.
121. **Tempo's baseline is the team's early / middle / late mix on possessions that started the same way**,
     shrunk toward the league's by 100 pseudo-possessions. Without the start type the model would win by knowing
     the ball came off a turnover.
122. **The tempo head sees only what was known when the possession started.** Context is normally read just
     before the deciding event (decision 11), which is right for "what happens next". For "when does it happen"
     it is a leak by construction: a timeout, a foul or a substitution in the middle of a possession says time
     has passed (late share is 57% after a timeout against 34% otherwise). With that context the lift was
     -0.0295; without it, and without the lineup features, it is -0.0228 (-0.0239 to -0.0217) on 2025-26 and
     -0.0259 (-0.0276 to -0.0242) on late 2024-25. Top pick right 52.2% against 50.5%. The smaller number ships.
123. **The older heads keep their context as it was.** Predicting what happens next from the moment before it
     is what they were built and logged to do.
124. **Leakage tests cover the new features and have teeth for the new labels**: scrambling now rewrites style
     and tempo, the standard pregame and in-game checks run over every new column, and two tests feed the guard
     a feature built from the possession's own style or tempo and require it to be caught.

### Team reports
125. **Four outcome families and one situation were added**: style share of shots (ten rows), assisted share of
     made baskets, early and late share, fast-break share; and the two-for-one window. A team has 301 to 391
     candidate rows on a full season, and 215 to 285 sixteen games into 2026-27 where it had 115 to 154 before
     this step. The stand-in was given the same outcomes so the half-season validation still scores every
     method on the same cells.
126. **No tempo rows in "after a timeout" or "defense in the penalty".** Both flags are read mid-possession,
     so a late first action there is partly arithmetic.
127. **The validation was rerun on the larger cell set and the 2.1 decision holds, with one number worse.**
     2025-26: 5,815 team cells level with the stand-in, +0.000003 (-0.000003 to +0.000009); 2,644 player cells
     ahead, -0.000740 (-0.000837 to -0.000650); coverage with drift 0.900 and 0.898. But for the top ten rows a
     report would show, 90% intervals held 87.0% with drift (293 rows; 87.7% on 2024-25), down from 90.5% when
     there were about half as many candidates to pick from. The stand-in as exported: 61.9%; with drift added,
     86.2%. Picking ten from twice as many rows is harder on an interval, and nothing here corrects for it. The
     README says 87.0%.
128. **PyMC rerun on the larger set: still not worth a sampler.** 70 seconds now (17,695 parameters, r-hat 1.009,
     no divergences). 2025-26: team cells -0.000005 (-0.000011 to +0.000000), player cells -0.000602 against the
     fast fit's -0.000740. 2024-25: team cells -0.000013 (-0.000019 to -0.000008), clear of zero for the first
     time, player cells -0.000468 against -0.000515. Summed over all trials the fast fit is ahead on 2025-26 and
     the two are even on 2024-25.
129. **Rows are ordered by how many posterior standard deviations the deviation clears the threshold by**, which
     ranks exactly as the probability does but does not saturate. After a full season dozens of rows show
     "100% likely", and the old tie-break was the row id.
130. **On a full season most of a team's top ten are "all possessions" rows** (how its style or tempo mix differs
     from the league's), because those have the most data. I did not add a rule to mix in situational rows.

### Contract, app, sample
131. **Contract 1.3.** Manifest: three to five heads, `logged_before_tipoff` on each, and a `labels` list with
     each label's source, when it is defined, and its share of possessions. Scorecard: up to five heads.
     Replay: step 2.2 fields on `actual`, two more entries in `pred`. Team report: four more outcome families.
     All additions are optional; 1.0 to 1.2 exports validate and render.
132. **The replay shows the two new heads but the guess mode still asks about three.** Picking one of ten shot
     styles before every possession is a chore, not a game.
133. **The simulator writes descriptors, assists that depend on the shot, scorer tags and a pace per team**, plus
     one planted style quirk (a team that triples its pull-ups in the fourth quarter) that a test recovers. Pace
     is drawn after everything else so the eight teams are the ones the older tests know.
134. **`inspect` prints the new labels beside each possession**, so they can be read against the raw actions.

## Step 2.3, a transformer over possession tokens (2026-11-26)

Numbers are from three seasons (`data/real3`), the README's footing: 1,673 training games plus 295 for early
stopping, held out late 2024-25 (492 games) and 2025-26 (1,230 games). Differences are transformer minus trees,
paired on the same possessions, 95% interval from resampling whole games.

### The answer
135. **The transformer replaces the trees for one prediction of five: shot style.** -0.0031 (-0.0046 to -0.0017)
     on late 2024-25 and -0.0018 (-0.0026 to -0.0008) on 2025-26, with a second training seed agreeing, and with
     seeds 7, 11 and 23 agreeing in a separate check. Top pick right 30.2% against the trees' 29.9% on 2025-26.
     That is between an eighth and a quarter of what the trees already gained over the baseline. Real, and small.
136. **Everywhere else it is level or behind, and stays an experiment there.** Who finishes: level, then behind
     (+0.0008, +0.0004 to +0.0011). How it ends: behind on both (+0.0044, +0.0052). Shot location: ahead on one
     split, behind on the other. Tempo: behind on both (+0.0047, +0.0042).
137. **What the sequence is worth, measured.** The third configuration is the same network with the sequence
     switched off. Without it the network is behind the trees on every head (by 0.002 to 0.013). Adding the
     sequence buys 0.006 to 0.007 on shot style, 0.008 to 0.009 on tempo, 0.002 on finisher, 0.001 to 0.004 on
     shot location, and nothing on ending type (slightly worse). So the gain on style is the sequence, and on the other heads the
     sequence closes most of the gap to the trees without crossing it.

### Two things the rule, read literally, would have got wrong
138. **Tempo looked like a win and was an input advantage.** First run: the transformer ahead of the trees on
     tempo on both splits, and again with another seed. The reason was in the inputs. Position k receives
     possession k - 1 as a token, including its fouls, timeouts and outcome, and step 2.2 had denied the tree
     tempo head anything read at its own deciding event without giving it a substitute. Giving the trees the
     previous possession's late context and outcome (`features.LAG_TEMPO`, nine columns, registered as in-game
     and leak-tested) improved them by 0.006 on both splits, and the transformer is now behind them. The fix
     ships: the tree tempo head goes from -0.0228 to -0.0290 against its baseline on 2025-26. I changed the
     trees after looking at held-out results; the effect is seven times the width of its interval.
139. **A win must hold for a second training seed.** The interval that decides a replacement is about which
     games were held out; it says nothing about the training run. Between two runs with different inputs, shot
     style went from "ahead, level" to "ahead, ahead". So the kept configuration is trained once more with the
     next seed (about a minute), and a head changes hands only if it is ahead on both splits both times. This is
     stricter than the rule I was given and can only prevent a replacement. Shot location shows why: ahead on
     the first split with seed 7, level with seed 8.
140. **Not done: averaging seeds.** The mean of three runs was better than any one (shot style -0.0065 and
     -0.0052; shot location ahead on both splits). An ensemble is a fourth configuration; the step allows three.

### The model
141. **Three configurations and no more**: "small" (64 wide, 2 layers, 123,126 parameters), "wide" (128, 3 layers,
     523,638) and "no_history" (small with the sequence off). The one with the lowest validation loss is kept:
     small, 6.6334 against 6.6369 and 6.6551. Held-out games play no part in the choice.
142. **Hardware and time.** Apple M3 Max, CPU only, 8 threads, PyTorch 2.15.0. All three configurations and the
     second seed: 327 seconds on 1,673 training games, far inside the hour a season the step allows. The kept one
     alone: 62 seconds, 8 epochs.
143. **Same inputs as the trees, same baselines, same rows.** Every column the transformer reads is one of the
     trees' registered features (a test checks it). Each head adds its output to the log of the baseline and
     starts at zero, so an untrained network is exactly the baseline, as LightGBM's `init_score` makes the
     trees. Scoring uses `evaluate()` on the trees' own row masks.
144. **Leakage is handled by where things sit.** Position k gets the start-known context of possession k and
     everything about possession k - 1, under a causal mask. The tempo head reads the trunk alone; the other
     heads also get k's late context and its five, fused in after the trunk. The self-check perturbs labels
     from k onward, features after k, and k's own late context, and requires predictions up to k (and tempo at
     k) not to move at all; it also requires earlier changes to move later predictions, and it catches a copy
     of the model that is fed possession k's own outcome.
145. **Player identity is an embedding, learned from training games; anyone first seen later shares one.** The
     trees have no player identity, only each player's pregame numbers. I count this as the model, not as an
     extra input: it is what a network can do with an id and a tree cannot.
146. **The sequence is the game's eligible possessions.** Heaves and possessions cut off by the horn are skipped.

### Plumbing
147. **PyTorch runs in its own process.** PyTorch and LightGBM each load an OpenMP runtime, and on macOS two in
     one process abort it. The documented escape hatch (`KMP_DUPLICATE_LIB_OK`) is described by its own error
     message as unsafe, so `transformer.py` writes the arrays to a temporary file, starts
     `python -m tendency.transformer_net`, and reads probabilities back. A test checks that module never loads
     LightGBM. PyTorch is an optional extra; without it the pipeline says so and the scorecard has one model.
148. **Contract 1.4.** The scorecard gains an optional `models` list and, per head, `model_id` (its primary
     model) and `challengers` (the other model's results on the same possessions, its paired difference against
     the primary, and the second seed's verdict). Replays show each head's primary model. Exports made without
     PyTorch, and 1.0 to 1.3 exports, validate and render.
149. **The pregame log is untouched.** A frozen model is still three LightGBM heads; shot style is not logged.
150. **CI installs CPU-only PyTorch** so the leakage test runs there, from PyTorch's CPU wheel index.

## Step 2.4: coach-decision heads (2026-11-26)

Profiled on 3,931 real games (2023-24 to 2026-27, 241 of them from the live feed) before anything was designed.

### The dead-ball table
151. **A second table beside the possession table, built in the same pass over the same files**
     (`tendency/stoppages.py`, written to `processed/stoppages.parquet`). One row per stoppage: 634,384 rows,
     161 a game. A row is one whistle or one made basket and everything logged before play resumes. A live
     action (a shot, a rebound a player pulls down, a steal, a block, a turnover with a steal) ends it. A new
     whistle after the clock has run opens a new row; events at the same clock are one whistle.
152. **A made basket and a made last free throw are rows.** No substitution is allowed there, but a timeout is,
     and 23,724 of 42,178 full timeouts follow a made basket. The team scored on calls 99.5% of those (23,724
     against 124), so after a basket or a made free throw only that team gets a decision row. Splitting the row
     at the last free throw keeps the score and the run current for the timeout that follows the free throws.
153. **A timeout belongs to the stoppage before it when it comes within 8 seconds of game clock.** Of the
     timeouts that follow a whistle or a basket, 66% carry the same clock and 93% come within 2 seconds. Later
     than 8 seconds, or after a live action, the timeout was called with the ball in play: its own row
     (`timeout_live`, 4,392 of them) and never a decision row, because there is no matching row for the moments
     nobody called one.
154. **Mandatory timeouts are not decisions, and the feed's own tag does not find them.** The `mandatory`
     qualifier sits on 72% of full timeouts: it marks the ones that fill a quarter's two television slots,
     asked for or not. So the table applies the rule instead: a timeout is due at the next dead ball when none
     has been taken in the quarter with 6:59 left, or fewer than two with 2:59 left. Checked against the data:
     at the first foul, dead-ball turnover or loose ball while one is due, a timeout follows 97.5% of the time
     (5,879 cases; 99.4% at fouls), and the first of a quarter is charged to the home team 99.1% of the time.
     Stoppages where one is due are left out of the timeout head.
155. **Personal fouls are counted here and checked against the feed.** The feed prints each player's running
     count on every foul ("(3 PF)"). This table's count matches on 151,195 of 151,195.
156. **The run in progress is two numbers per team.** Points in the last 10 possessions (both teams' together,
     read from the possession table), and points scored since the other team last scored.
157. **Substitutions between periods come from the lineups, not the log.** The feed often leaves them out, so a
     `period_break` row holds the difference between the five who ended one period and the five who started
     the next. Lineups are rebuilt exactly as the possession table rebuilds them.
158. **Substitutions with no whistle before them get a row of their own** (`unlogged`, 0.7 a game). The feed
     missed what stopped play; they are in the table and in no decision.
159. **The pregame log does not build this table.** `build_possessions` takes a flag that only the full
     pipeline sets, so `train` and `predict` read and write exactly what they did before. A test checks it.

### Which three, and which were left
160. **Kept the three the roadmap suggested**, after checking each label on real games: a timeout at a
     stoppage, a player sitting after a foul, and who closes a close game. I did not stop to ask; the roadmap
     says to pick the cleanest three and say which were dropped.
161. **Late deliberate fouls: not built.** The scorer's `take` descriptor marks them (2,711 fouls; about two in
     three come in the last minute of the fourth quarter or overtime, nearly all by the trailing team). The
     label is clean. It is also one narrow situation that the score and clock nearly decide, and the step
     allows three heads.
162. **Challenges: not built.** 1,073 in 3,931 games. The feed logs a challenge as a timeout with subType
     `challenge` and has no replay events at all, so it never says which call was challenged or whether it
     worked. Without the call at stake there is nothing to condition on.
163. **The next substitution in general: not built.** Who replaces whom is a choice among every pairing on the
     roster. Foul trouble is the one slice with a yes-or-no label at a single whistle.

### The three heads
164. **Timeout.** One row per stoppage and team, in regulation, when no mandatory timeout is due and the team
     has used fewer than seven. Yes means the feed charged that team a full timeout there. Overtime is left out
     because the table does not track overtime grants. 761,850 rows on three seasons, 3.6% yes.
165. **The timeout baseline already knows the run.** It is the league's rate for the kind of stoppage (after a
     score, a foul, anything else), the part of the game (first three quarters, fourth, last three minutes) and
     the opponent's unanswered points (0 to 3, 4 to 6, 7 or more). Step 2.2 taught this: a baseline that lacks
     the obvious thing makes the model look clever for learning it. On 2025-26 the run bucket alone is worth
     0.0096 of log-loss (-0.0101 to -0.0090) over the same table without it. The trees then add 0.0288, mostly
     from clock structure the table cannot hold: seconds until a mandatory timeout would come anyway, time
     since the last one, the exact stoppage. Finer run features add only 0.0013 beyond the three buckets.
166. **A player sits after a foul.** One row per personal foul, first to fifth, by a player on the floor.
     Yes means he was substituted out before the clock ran again (free throws included). The sixth foul is a
     disqualification, not a decision. Baseline: the league's rate for that foul number in that period. The
     strongest added input is how long he has been on the floor: a player near the end of a normal stint comes
     out anyway.
167. **A foul near the end of a period is a "no" even if he sits to start the next one.** The label is what
     happened at that whistle. The clock is a feature, so the model learns it; the report section should be
     read the same way.
168. **Who closes.** A game is close when it is within five points as the last five minutes of the fourth
     quarter begin (27.8% of games). The closing five are the team's five with the most seconds in those five
     minutes, which holds up through offense-defense substitutions; they play 93.9% of the team's seconds
     there. Each player who had played before the fourth quarter gets a row, predicted as the third quarter
     ends. Baseline: how often he closed for this team in earlier close games, pulled toward the league's rate
     for starters (79%) or bench players (22%).
169. **The closing head is scored only on games that turned out close.** Nobody knows that when the third
     quarter ends, and the model is not told. It is a statement about who closes given that the game is close,
     which is the question a scout asks. Eighteen closers of about 10,900 had not played before the fourth
     quarter and are not rows.
170. **Every baseline and prior counts games that tipped off strictly earlier**, this season in full and
     earlier seasons at half weight, the same discount the possession features use. The first night of the
     first season starts from a fixed guess (5%, 20%, 50%) with 20 rows of weight.
171. **One team feature per head: how far the team has run from its baseline in earlier games.** A coach's
     habit, as a number. It is worth 0.001 to 0.002.
172. **Same splits, same `evaluate()`.** A yes-or-no head goes in as two columns. The scorecard does not print
     "top pick right" for these: with 96% of timeout rows a no, it says nothing.
173. **Trees only.** The transformer reads possessions; these rows are stoppages, fouls and players. Not tried.
174. **All three beat their baselines on both splits, so none was cut.** Numbers are in the README.

### Leakage
175. **Two guards and a registry** (`tests/test_coach.py`). Cutting a game's feed off at any point leaves every
     earlier stoppage row identical, so a row holds only what had happened. Rewriting what every bench did in a
     game and in all later games (every team calls time, every fouler sits, the bench closes) leaves that
     game's baselines and priors unchanged; rewriting earlier games moves them. A third test lists every
     feature of every head and fails if one is neither a whistle snapshot nor an earlier-games count.
176. **Lineup repair still reads ahead within a period**, as it does for possessions: a player seen acting
     before any substitution is taken to have started the period. That is data repair, not an outcome.

### The report, the contract, the app
177. **The team report gets one section, "What the bench did".** Timeout rate by opponent run, the rate of
     sitting a player at seven foul-and-period situations, and who closed. Each team rate is a beta posterior
     that borrows from the league, with the prior's strength set from how much teams differ in that cell and
     capped at 200 pseudo-rows or half the league's sample (uncapped, a team with 1 of 9 was shown an interval
     three points either side of the league's rate, which nine fouls cannot support); the row shows the count, the rate, a 90% interval and the league's rate with its n. Closers carry a plain
     interval on k of n. The season's games are all used: this is description, not a held-out score.
178. **Descriptive framing is in the data, not only the page.** The section's note says these are descriptions
     and not grades, and travels in the JSON. Nothing computes or shows what a coach should have done.
179. **Contract 1.5.** Manifest: three more head ids, optional `kind` and `unit` on a head, an optional
     `stoppages` block (rows by kind, the foul-count check, timeouts set aside, decisions not modelled and
     why). Scorecard: up to eight heads. Team report: optional `coach_decisions`. A 1.4 export validates and
     renders; the app shows the new sections only when they are there.
180. **No new dependency.** The beta interval uses SciPy, already required.

### The simulator
181. **The simulator now behaves at stoppages**: it counts personal fouls and prints them the way the feed does,
     sits a player whose fouls outrun the period (one team more readily), fouls players out, charges mandatory
     timeouts, calls more timeouts the longer the other team's run, and logs a few challenges and take fouls.
     These draws come from a second generator so the possession stream keeps its own.
182. **Two older tests were made less lucky, not looser.** One used a single "control" team whose
     fourth-quarter pull-up share happened to sit at zero; closing lineups really move that mix a little, so it
     now requires every other team's deviation to be under half the planted one. The other probed possession
     60 of one game, which became a heave; it now takes the first eligible possession from 60 on.
183. **A decision head needs 200 training rows with both outcomes**, or it is reported as not fitted with the
     reason. The synthetic sample has 293 closing rows.

## Step 3.1: defense proxy fingerprints (2026-11-27)

The roadmap has no step 2.5: Phase 2 ended at 2.4. "Continue onto step 2.5" was read as the next step in the
roadmap's order, which is 3.1.

### What a fingerprint is
184. **Seven outcomes of an opponent possession**: the share of its shots from each of five areas (rim, paint,
     midrange, corner three, above-the-break three), whether it ended in a foul drawn, whether it ended in a
     turnover. Those are the three things the roadmap names. "Forced" turnovers are all opponent turnovers:
     the possession table does not separate a steal from a travel, and the usual defensive turnover rate
     counts both.
185. **"Post-game" is read as "from finished games, looking back"**: a season-to-date description in the team
     report, not a pregame prediction and not a per-game card. One game has about 100 opponent possessions,
     which supports an interval of roughly eight points either side on rim share; that is not worth a row.
186. **Expected is each opponent's own offense against every other defense.** For defense D against offense O
     the bar is O's rate in the same season in its possessions against the other 28 or 29 teams, so D never
     sets its own bar. Those rates are pooled across the 30 offenses with the layer's own estimator
     (`eb_normal`), so an opponent seen for two games does not carry a wild rate. The pooling itself and the
     start-type shifts below are also learned without D's possessions. A test rewrites everything that
     happened against one defense and requires its expectations to be bit-identical.
187. **Expected also follows how the possession started.** In 2025-26, 41% of shots on possessions that began
     with a turnover came at the rim, against 27% after a made basket. How an opponent's possession starts is
     decided by what the defense's own OFFENSE just did, so without this step a team that turns the ball over
     is charged with the fast breaks it gave away. The step is the league's contrast between start types on
     the logit scale, added to each opponent's rate, with an intercept solved so that the opponent's own mix
     of start types returns its pooled rate. Tried with and without on 2024-25: the expectation alone predicts
     second-half shot locations 0.0013 better with it (0.47193 against 0.47324); fouls and turnovers do not
     care. The gain the defense row adds on top is the same either way. Kept.
188. **A deviation is relative to the league's other defenses, not to an absolute.** If one defense is
     extreme, every offense's rate "against everyone else" includes it, and the other 29 look slightly the
     other way. With 30 teams that is a thirtieth of the effect. With eight simulated teams and large planted
     effects it shows: the sample's control teams sit about a point off zero on the planted outcomes.

### The estimate
189. **The tendency layer does the pooling and the intervals, unchanged.** `defense.candidates` writes rows in
     the layer's own format (count, trials, baseline logit, baseline variance, group) and `layer.estimate`
     fits them: deviations for one outcome share a normal prior across the 30 defenses, centred on zero
     because the expectation is the null. The opponents' sampling noise enters the interval as baseline
     variance. `tendency_layer.py` was not edited.
190. **Drift is measured the layer's way, on an earlier season**: the spread of a defense's deviation between
     the two halves of that season that binomial noise does not explain (0.086 on the logit scale from
     2024-25, about 1.6 points at a 25% rate). Without it the 90% intervals held 66% of second-half
     deviations in 2025-26; with it 93% (69% and 90% the year before).
191. **Same threshold as the offense rows**: a difference under one percentage point is not worth a scout's
     time, and each row carries the probability it is beyond that. The section shows all seven rows in a
     fixed order, so nothing is selected and no ranking is needed.

### The check, and what it cut
192. **Half-season check, scored game by game** (`defense_validation.py`). Everything is fitted on the first
     615 games of a season; each method then gives a probability for every opponent possession of the last
     615. Scoring by possession rather than by season total matters here because the opponent changes every
     night. The reference is "what tonight's opponent usually does", with no defense in it: a defense row that
     cannot beat that says nothing about the defense. Differences carry a 95% interval from resampling
     second-half games.
193. **Team rows ship.** On 2025-26 the pooled fingerprint beats the opponents-only reference on all three:
     shot locations -0.000574 (-0.000748 to -0.000391), fouls drawn -0.000124 (-0.000225 to -0.000038),
     turnovers -0.000407 (-0.000605 to -0.000212). On 2024-25: shot locations -0.000396 (-0.000608 to
     -0.000186) and turnovers -0.000337 (-0.000556 to -0.000127) again clear zero; fouls drawn do not
     (-0.000094, -0.000237 to +0.000035). The foul row stays, because the roadmap names it and its interval is
     honest, and the README says it carried over in one season of two.
194. **The opponent adjustment is most of the value for shot location.** Against the unadjusted number (what
     the defense allowed, pooled toward the league, no account of the schedule) the fingerprint is 0.0037
     better on 2025-26 shot locations and 0.0030 on 2024-25. For fouls and turnovers the adjustment is worth
     0.0003 to 0.0004 in 2025-26 and nothing measurable in 2024-25.
195. **Lineup rows were built, checked and cut.** The roadmap asks for the shot profile allowed "by a
     lineup". Two kinds of unit were built with the same machinery: one five-man lineup (at least 100
     defensive possessions), and the lineups that include one player. A unit's rate is pooled toward "the
     same opponents, moved by this team's pooled deviation in its other possessions". The reference is the
     team's own row applied whoever is on the floor. Neither kind beat it in either season on any of the
     three outcome groups (six comparisons a season; every interval includes zero; player rows on 2025-26
     shot locations -0.000021, -0.000043 to +0.000001). Five-man lineups are also simply thin: 51 in the
     league had 100 possessions in the first half of 2025-26 and 25 in the second.
196. **A second, sharper check, decided before looking: only the rows a report would single out.** An
     average over 2,100 player rows could hide a few real ones, and a hand-built league with one strong rim
     protector in ten teams does come out "level" on that average. So the same comparison was run on only the
     rows at least 90% likely, after the first half and with drift, to sit more than a point from the team's
     other possessions. For players' shot locations that is 13 rows in 2024-25 and 9 in 2025-26, and they
     predicted the second half no better than the team's row either (+0.000079, -0.001337 to +0.001593;
     -0.000582, -0.001410 to +0.000229). One lineup row and one player turnover row also cleared the bar, with
     the same result. Full-season on/off contrasts look large and plausible (the biggest rim-share drops belong to
     well-known rim protectors), but that is a description of who shared the floor with whom, not something
     this data shows carrying forward. No report shows unit rows. The code stays so the check reruns on every
     export, and the scorecard prints both versions of it.
197. **Three configurations, chosen on 2024-25 and confirmed on 2025-26**: the start-type step (kept), units
     pooled toward the team's raw deviation elsewhere (replaced: it threw away the league-level pooling and
     was slightly worse than the team row), units pooled toward the team's pooled deviation (kept as the unit
     estimate, then cut by the check). Nothing else was tuned.

### Not built, and the join if it is wanted
198. **Who guarded whom is on disk and is not read.** The roadmap expected per-game matchup data to need
     stats.nba.com. It does not: the mirror's `matchups_{season}.csv` archives, already downloaded for player
     names, hold it for all 1,230 games of each of the three complete seasons (about 986 partial possessions
     a game, 9 opponents per defender-game). Checked rather than assumed: `person_id` is the OFFENSIVE player
     (his matchup shot attempts track his shots in the possession table at r = 0.95; the other reading gives
     0.51) and `matchups_person_id` the defender. Left out because the roadmap says to ship without it and a
     "matchup spread" needs its own design and check. The join: `game_id` (as an integer) and the two person
     ids against the possession table's game and lineups; spread per defender is the concentration of
     `partial_possessions` across the opponents he shared the floor with, normalised by
     `percentage_total_time_both_on`. There is no archive for 2026-27 yet. The archive's `switches_on` column
     is all zeros and would be a scheme label besides; it must not be read.
199. **The league's season-level defensive statistics are not used.** They are season aggregates with no
     game-level filter, they need nba.com, and one of them counts how often a team plays a named scheme,
     which rule 7 keeps out of this project's labels. If wanted, it joins on team and season and can only be
     shown beside a fingerprint, never used to explain a row.
200. **No coverage is named anywhere.** The section's note states the limit without a list of names, and a
     test fails if a scheme word appears in any exported defense text. Shot "zones" are called areas in the
     new text for the same reason.

### Contract, app, simulator
201. **Contract 1.6.** Team report: optional `defense` (note, baseline, season, counts, seven rows with expected
     rate, allowed rate, pooled difference, interval, n, k and the probability it is beyond a point).
     Tendency validation: optional `defense` (the half-season check: three scopes by three outcome groups,
     every method's log-loss, the difference from the reference with its interval, the picked-rows check,
     interval coverage, drift). A 1.5 export validates and renders; the app shows the new parts only when
     they are there. "defense proxies" leaves the manifest's not-built list.
202. **The pregame log is untouched.** `train`, `predict` and `score` import nothing from the defense modules
     (a test checks). The fingerprint is computed at export time from the possession table that already
     exists; no new processed file.
203. **The simulator's defenses now leave a mark**: one team's opponents get to the rim less (odds x0.6), one
     forces turnovers (x1.5), and one has a rim protector (x0.5 while he is on the floor). Nothing is planted
     on fouls, so the sample has a built-in negative: its foul row is "level". The probabilities changed, so
     every simulated game changed.
204. **Two older tests were made less lucky, not looser.** Both leaned on how many close games a draw holds,
     and the new draw holds fewer (48 against 57; the planted star was on the floor for 80 clutch possessions
     against 199). The planted clutch quirk used to require a 90% probability on that one row; it now requires
     what must hold in any draw: the quirk is in the raw data, the row points the right way, is shrunk, and is
     the largest clutch row on his team. The scorecard test required more than 100 held-out rows for every
     decision head; the closing head had 97 in one split, so the floor is 50.
205. **No new dependency.**

## Step 3.2: LLM-written team summaries (2026-11-27)

Roadmap step 3.2, brief sections 7 and 12. The rule is the brief's and is absolute: the model sees one team's
tendency table and writes only from it. Every decision below was made without asking.

### What the model is given
206. **"That team's tendency table" is the offense table on the team page**: the rows under "Team report", in
     the order shown. The defense rows and the bench section are not part of it. The brief's wording is "top
     ten tendencies per team ... plus a short LLM-written summary built only from that table".
207. **The table is rebuilt exactly as the app prints it** (`summaries.summary_table`): the same strings to the
     same decimal, with "2.8 points below baseline" where the page prints "−2.8 pts". So "a number in the
     table" means a number a reader can find on the page. Python and JavaScript round a tie differently
     (2.25 prints as 2.2 and 2.3), so the Python side rounds half up as `toFixed` does; the two were compared
     on all 680 rows of three exports and agree.
208. **The model is not told which team it is, and players reach it as placeholders** (`PLAYER_A`). The roadmap
     asks that it never answer from memory about the team or its players. Telling it to forget is a request;
     not telling it who they are is a guarantee. Names are put back after the check, and the check runs again
     on the text as it will be shown. A test sends the whole synthetic export through and asserts that no
     roster name is in any request; the same held for 881 real names on a scratch copy of the real export.
209. **The request holds nothing else.** The system prompt is the checked-in file, sent as it is, with nothing
     filled in. The one user message is the table as JSON. No tools. The reply is constrained to a JSON shape
     (`output_config.format`). A second attempt adds the discarded draft and what the check said about it,
     both in placeholder form.

### The check
210. **Each sentence cites the rows it was written from, and is checked against those rows only.** The roadmap
     asks for a validator that rejects "any number not present in the table". Checked against the whole table,
     a sentence could pair one row's difference with another row's sample size and pass. Checked per row it
     cannot.
211. **What is checked** (`summaries.check`): every number is in the cited rows as printed; a number written
     as a word ("four", "twice", "second half") is rejected unless the row's own label has it ("Two-for-one",
     "Fourth quarter"); every capitalised word is a name or label in the cited rows, and the first word of a
     sentence must come from the row or from a short list of ordinary openers; the row's direction word
     follows its difference, and a single-row sentence has no word pointing the other way; a difference comes
     with its interval or its sample size; a row whose interval includes zero says "zero"; no markup; one to
     five sentences; each row used once.
212. **Uncertainty is stated as a range, not as "give or take".** The roadmap's example is "about 4 points
     more, give or take 3, on 140 shots". The intervals are not symmetric (a row at +12.1 runs from +4.6 to
     +22.7), so one give-or-take figure would misstate one side, and "about 4" is a number the table does not
     print. The summary gives the difference, the interval's two ends and the sample, each as printed.
213. **Strict on purpose.** A sentence wrongly discarded costs one more request or a templated summary. A
     sentence wrongly kept breaks the one rule of the step.
214. **What the check cannot do.** It cannot tell whether the model chose the rows worth reading, or whether a
     correct number is called the right thing ("4.8 points" for a 4.8% rate would pass). A row's own label may
     hold a word that points the other way ("16 s or more"), and the sentence is allowed that word as often as
     the label has it. A name typed in lower case would pass. The Method page says the first of these.
215. **A gap found and closed while testing**: a sentence on two rows that point opposite ways holds both
     "above" and "below" whichever way round they are. The check now requires each row's direction to be the
     next direction word after its own figure.

### The fallback, and where the step runs
216. **One more try, then the template.** A discarded draft gets one request that is told why. If that fails
     too, three sentences are filled in from the first three rows by a fixed template, which passes the same
     check, and the report records how many drafts were asked for and how many were discarded.
217. **A network or API failure is not a rejection.** `summarize` stops, keeps what it has written, and picks
     up where it left off when run again. A build with `--summaries llm` does not throw away ten minutes of
     work: the remaining reports get the template and the log says to run `summarize`.
218. **The default never touches the network.** `--summaries keep` (the default for `sample`, `build`, `bulk`
     and `run`) writes the templated summary, or keeps a machine-written one already in the output folder
     when it was written from exactly this table. `--summaries llm` also asks the model. `none` leaves them
     out. CI and the tests send nothing.
219. **`python -m tendency summarize <export>` writes summaries into an export already on disk.** The roadmap
     says "at export time"; `--summaries llm` does that. But a three-season build takes over ten minutes and
     thirty summaries take about one, so the separate command is the one to use, and it brings an older
     export up to this contract.
220. **A summary is kept only while its table stands.** Reuse needs the same table hash and a passing check.
     `python -m tendency validate` now refuses an export in which a summary does not match the table beside
     it, so a hand-edited or stale summary cannot ship. The app's own validator checks only the shape.
221. **The bundled sample carries templated summaries.** There was no API key in this environment. Replacing
     them is `python -m tendency summarize app/data` and a commit; a later `python -m tendency sample` keeps
     them as long as the simulated tables do not change.

### The model
222. **`claude-opus-5-5`, medium effort, at most 8,000 tokens** (`--model` or `--summary-model` to change it).
     The API's server-side fallback is on, so if a safety classifier declines a request it is rerun on the
     model Anthropic recommends. `generated_by.model` records whichever model answered.
223. **The key is read from the environment** (`ANTHROPIC_API_KEY`, or `ANTHROPIC_AUTH_TOKEN`) by the SDK and is
     never written to a file, a log or the export. With no key, `--summaries llm` stops before the build starts.
224. **One new optional dependency: `anthropic`** (the `llm` extra), the official SDK for the one API the
     roadmap names. Nothing imports it unless a summary is asked for.

### Contract and app
225. **Contract 1.7.** Team report: optional `summary` (`generated_by` with kind, model and prompt hash;
     `table_hash`; sentences, each with its rows; drafts asked for and discarded). Manifest: optional
     `summaries` (the rule in words, who wrote how many, how often a draft was discarded). A 1.6 export
     validates and renders. "LLM-written summaries" leaves the not-built list.
226. **The app says who wrote the paragraph, every time.** Machine-written: the model's name, "from the N rows
     below and nothing else", and that it was checked. Templated: shown as a list and labeled "No language
     model wrote this". Each sentence carries the number of the row it cites, and the rows are numbered.

### What was and was not measured
227. **The rejection rate over 30 teams was not measured: no request has been sent to the API.** (True when
     written; see 230 for the run made after the merge.) What was
     done instead, and it is weaker: a separate model session was given only the prompt file and the 38
     placeholder tables (30 real, 8 synthetic) and wrote a summary for each. One of 38 was discarded, for
     being 153 words against a cap of 150 that the prompt did not state; the cap is now 180 and the prompt
     says 140. That run also showed where the prompt could be read two ways, and those lines were rewritten
     afterwards, so the final prompt has not been through even this.
228. **The check does have teeth on that text.** Each stand-in draft was corrupted one way at a time (a figure
     off by 0.1, the difference rounded, another row's sample, a reversed direction, a named team, a named
     player, a made-up count, a number as a word, the interval and sample removed, "zero" removed): 1,309
     corruptions, all caught.
229. **Tests use a fake client, and one drives the real SDK against a local transport** to assert what leaves
     the process: the path, the beta header, a body of six fields, one user message that parses back to the
     placeholder table. CI installs the `llm` extra for that test and sends nothing.

### The first real run (2026-11-27, after the merge; this replaces 227)
230. **Rejection rate over all 30 teams: 0 of 30 drafts discarded.** `python -m tendency summarize
     data/real_export` was run with a key on the four-season export (2026-27 through Nov 22). All 30 summaries
     were written by `claude-opus-5-5` on the first draft, none was retried and none fell back to the
     template. The API accepted the request as built, JSON output format and server-side fallback together,
     and no request was answered by a fallback model.
231. **Zero of 30 is not a rate of zero.** A true rejection rate of about one in ten gives 30 clean drafts
     about one time in twenty, so "under one in ten" is what this run supports. The retry and the template
     stay.
232. **The 30 were read against their tables afterwards, because the check cannot see everything (214).** By
     script: every stored hash matches its table and every summary passes the check again; each of the 143
     cited rows is described with its own situation and outcome; no placeholder is left in any sentence. By
     eye: in each of the 23 two-row sentences every figure sits with its own row, and the 7 player rows carry
     the right name (one with a diacritic). Nothing wrong was found.
233. **What the summaries are like.** All 30 have four sentences; 94 to 164 words, median 116; three run past
     the 140 the prompt asks for and none past the cap of 180. Row choice follows the prompt: 128 of the 162
     rows whose interval excludes zero were cited, 15 of the 138 that include it, and one summary cited a
     zero-including row while two zero-excluding rows went unused (the prompt says "prefer", so this is
     allowed). The sentences keep close to the example form in the prompt. That is why nothing was discarded,
     and it also means a summary is a choice and pairing of rows more than a piece of writing. Left as it is:
     loosening the form would trade a rejection rate we have measured for one we have not.
234. **The cost of the run was not recorded.** The export keeps no token counts. The Console shows it.

## Step 3.3: the ask box (2026-11-28)

### What a question becomes
235. **A query is seven fields, never SQL from a model**: team, player, situation, outcome, season,
     comparison, compare_to. The roadmap lists six; `compare_to` is the other side of a comparison (a second
     team or a second season). Every field but the player's name is a value from a list the table itself
     supplies.
236. **One table, `processed/ask_cells.parquet`: a row per team or player, situation, outcome and season.**
     The numbers are the tendency layer's own (`candidates`, `estimate`), so a cell that is on a team page
     carries the page's figures: 300 of 300 rows on the real team pages and 80 of 80 on the sample are equal.
     DuckDB runs one parameterised SELECT against the Parquet file for each question.
237. **The possession table is not queried live.** The roadmap says "the tendency and possession tables". A
     rate counted straight off possessions has no pooling, which is what the layer exists to supply. What the
     possession table adds is carried in the same file: a cell too thin to estimate is listed with its count,
     so the answer is "12 of 31, too few to estimate" and not silence. Real data: 42,073 cells, 4,563 of them
     counted only.
238. **Every season gets cells, not only the latest.** How much cells move between halves is measured on
     another season, never the one described: the one before (what the team pages do), or for the first
     season on record the one after, so two seasons set side by side carry intervals built the same way.
239. **Each row carries two numbers.** The deviation from its baseline, which is what a team page shows, and
     its own pooled rate with an interval, which is what a ranking or a comparison is made on.
240. **Four comparisons.** Against its own baseline (the default); ranked across the league; against another
     team; against another season. Two rows side by side get the difference with its own interval, the rows
     treated as independent. A ranking is by pooled rate, and its sentence says how many other intervals
     overlap the one it names. The brief ranks by the lower bound of an interval; a league ranking cannot
     do that and still answer "who is highest", so it states the overlap.
241. **Intervals on a past season are about the games to come.** They include the half-season movement, so a
     full season's rate has an interval several points wide. The page says so beside every answer.
242. **Offense only, and a player's row is one thing.** Defense rows and coach decisions are not in the table.
     A player has "share of finishes while on the floor", inside a situation; anything else about a player
     is turned down in a sentence.

### Never from memory
243. **The answer sentence is filled in by a template, not written by a model.** The roadmap asks for "a
     one-sentence answer written only from those rows". A fixed template does that with certainty and with
     one model call a question, not two. The model's only job is translation.
244. **The model can return nothing but list values and a player's name.** It calls one of two tools with
     strict schemas. The name is cut to 40 name characters, matched against the players in the table, and
     never echoed when nothing matches.
245. **A refusal is one of six fixed sentences.** The model picks the reason (play call, coverage, injury,
     forecast or opinion, not in the table, outside the data); the words are in the code.
246. **Words from the model are dropped.** If it answers in prose and calls no tool, the question is sent
     once more with a line telling it to call one, and after that the reply is "could not be turned into a
     query". Its prose is neither shown nor sent back.
247. **`tool_choice` is `auto`.** The API guidance says this model family turns down a forced tool call, so
     the prompt asks for exactly one call, parallel calls are off, and the code checks that one came back.
248. **The model is sent no row of the table and no list of players.** It gets the prompt, the team names,
     the seasons and the situation and outcome labels, then the question.
249. **The model is told not to supply a player's team.** Rosters change and the table knows where a
     player's possessions were. Working out which team a nickname means is reading the question and is allowed.
250. **An empty result is the program's to report.** The model translates what was asked even when it doubts
     a row exists; "no row" and "too few to estimate" come from the lookup.
251. **The response shows its working**: who translated, the query, the SQL with its parameters, the rows.

### Baseline first
252. **The baseline is a keyword translator**: regular expressions over the table's own team and player
     names. It needs no model and no network, and the service uses it when no key is set, labeled as that.
253. **Thirty questions were written before either translator** (commit 38c3142): twenty the table can answer
     and ten it must refuse (two play calls, two coverages, two injuries, a forecast, a why, a box-score
     average, a payroll question that tells the model to answer from memory). A translation is right when
     every field matches; a few fields list more than one accepted value.
254. **The keyword baseline gets 27 of 30 on them, and that number flatters it**: the same hand wrote the
     questions and the keywords. So a second set was made: the same thirty meanings put into words by a
     separate model session that saw only each item's meaning and the team list. Each was read for meaning
     before anything was run on it, and none was edited.
255. **On the reworded set the keyword baseline gets 14 of 30.** Of the twenty answerable questions 6 became
     the expected query, 10 were refused by mistake and 4 ran with the wrong situation, which is the bad
     kind of error: a confident answer to a different question. All ten refusals were refused, 8 for an
     accepted reason. On neither set did it run a query for a question that had to be refused.
256. **The keywords were frozen at their first run on each set.** One pattern was changed before any run
     ("defense" as a reason to refuse, because "defense in the penalty" is a situation).
257. **The model's accuracy was not measured: there is no key here.** (True when written; see 272 for the run
     made after the merge.) A stand-in was run instead: a separate
     model session given the exact request (prompt, lists, tool schemas) and the sixty questions. It got 30
     of 30 on each set, with no argument outside its schema. This is weaker than a real run in four ways:
     one session saw all sixty, it is not the model the service calls, nothing went through the API, and
     five lines of the prompt were clarified afterwards from what it reported.
258. **Two of those clarifications name words from the reworded set** ("usage" for a player's finishing
     share, "in the bonus" for a defense in the penalty). Reworded items 5, 9, 12 and 20 are therefore no
     longer blind for the model's prompt. They stay blind for the keyword baseline.
259. **The bar for the model is the reworded set.** 27 against at most 30 on the written set cannot separate
     two translators. If `ask-eval --translator llm` does not clearly beat 14 of 30 on the reworded set, or
     runs a query for a question that must be refused, the model comes out and the keywords stay.
260. **The thirty measure translation, not answers.** Nothing is looked up. A test checks that every
     expected query is itself valid against the lists.

### The service and the app
261. **FastAPI, one working endpoint**: `POST /ask`. `GET /health` says what the service is reading and who
     translates, for the app's footer and for a host's probe.
262. **A question always gets a sentence.** Status is answered, no_estimate, no_row, refused or failed, all
     with HTTP 200. An empty question or one over 300 characters is a 422.
263. **A daily cap on questions sent to the model**: 300 per UTC day by default, then 429. Counted in memory,
     so a restart resets it. Keyword translation is not capped.
264. **The service needs DuckDB, FastAPI and the standard library**, plus the SDK when a model translates. A
     test imports it and checks that pandas, numpy, scipy and LightGBM are not loaded.
265. **Model `claude-opus-5-5` at low effort, no server-side fallback, no prompt caching.** The job is
     choosing from short lists. `ASK_MODEL` and `ask-eval --model` are there so a cheaper model can be
     measured before it is trusted. A declined request becomes the "could not be turned into a query" reply.
266. **Dependencies.** `fastapi` and `uvicorn` (new `serve` extra): the service; both are on the roadmap's
     list of boring tools. `httpx` (dev only): FastAPI's in-process test client needs it.
267. **Contract 1.8.** `ask_response.schema.json` is the service's reply, validated by both validators (the
     app checks each reply before showing it; `check-contract.mjs --ask` does the same in tests). The
     manifest gains an optional `ask` block, and "ask box" leaves `not_built`.
268. **The app's Ask view is behind an address the reader sets.** It is kept in the browser's local storage
     and nothing is sent anywhere until it is set. Without it the page explains how to start the service,
     and the rest of the site is unchanged.
269. **The table stays out of the export.** Thirty teams' cells over four seasons is closer to "a database of
     comprehensive statistics" than a team page is (docs/terms-check.md), so it sits in `processed/` beside
     the possession table and the service returns at most 30 rows a question.
270. **Example questions come from the table's own names**, so the sample offers questions about its
     placeholder teams. A test asks every one of them.
271. **Deployment is not built; the recommendation is a Vercel Function in the project that already serves
     the app, at $0 a month.** Checked on provider pages on 2026-11-27: the Hobby plan runs FastAPI on the
     Python runtime, allows 300 s a request and a 500 MB bundle, and its allowance covers this traffic many
     times over. It is for personal, non-commercial use, and it pauses the project when the allowance runs
     out. Runner-up: Google Cloud Run, also $0 inside a free tier with no end date, needs a billing account.
     Either way the model is the real cost: about 1.5 cents a question on `claude-opus-5-5` from list prices
     and a request of about 2,700 tokens (an estimate, not a measurement), so 20 questions a day is about $9
     a month and the daily cap bounds a bad day at about $4.50.

### The first real run (2026-12-03, after the merge; this replaces 257)
272. **Through the API, `claude-opus-5-5` at low effort translated 30 of 30 written questions and 30 of 30
     reworded ones.** All forty answerable questions became the expected query and all twenty refusals were
     refused for an accepted reason. Run with `python -m tendency ask-eval --translator llm` after one single
     question (`ask ... --translator llm`) had come back with the right query. The API accepted the request
     as built.
273. **The model stays (259).** On the reworded set it is 30 against the keyword baseline's 14: it got all 16
     of the questions the keywords missed, and none went the other way. It ran no query for a question that
     had to be refused.
274. **Sixty of sixty is not an error rate of zero.** A true error rate of about one in twenty gives sixty
     clean translations about one time in twenty. Four reworded questions (5, 9, 12, 20) use words the
     prompt was taught after the stand-in run (258), so the blind count is 26 of 26 reworded and 56 of 56
     in all. Every question was written by the author or by a model; none came from a user with a question
     of their own, and that is the test this run cannot stand in for.
275. **The written set cannot separate the two translators (27 against 30), as expected (259).** The
     reworded set is what the decision rests on.
276. **Not recorded: the cost of the run, and whether any question needed the second try.** The report does
     not print the number of calls, and the Console shows the spend. A cheaper model (`--model
     claude-haiku-5-5`) has not been tried.
277. **An empty key now says so (PR #18).** The first attempt at this run sent nothing: the key variable was
     exported blank, `ask` fell back to the keyword rules without comment and `ask-eval` said only "no API
     key". A blank variable now has its own message, and a fallback names its reason.

### The cheaper model, and the port (2026-12-03)
278. **`claude-haiku-5-5` also translated 30 of 30 written and 30 of 30 reworded questions through the API**,
     with all twenty refusals refused for an accepted reason: the same result as `claude-opus-5-5` on every
     question.
279. **The ask box's default model is now `claude-haiku-5-5`** (this replaces the model in 265). The sixty
     questions cannot tell the two models apart, and at list prices the smaller one is about a thirtieth of the
     cost: roughly a twentieth of a cent a question against 1.5 cents (estimates from a request of about 2,700
     tokens, not measurements). Twenty questions a day is then about 30 cents a month, and the daily cap
     bounds a bad day at about 15 cents. `ASK_MODEL=claude-opus-5-5` or `--model` puts the larger model back.
     Team summaries stay on `claude-opus-5-5`: that is writing, this is choosing from lists.
280. **What this does not show.** Questions harder than these sixty may separate the two models, and none of
     the sixty came from a real user. If the smaller model starts mistranslating questions that people
     actually type, add them to `ask_questions.json` and run both models again before switching back.
281. **The service's default port is 8010, not 8000.** The README serves the app on 8000, and the first time
     the service was started by hand it was opened in a browser on that port: a cached copy of the app
     loaded, asked the service for its data files and reported a missing manifest. The service now starts
     on its own port, prints that it has no pages, and answers `GET /` with a 404 that says where the app is.

## Step 3.4: live mode (2026-12-03)

### Feasibility first
282. **Live mode was not built. The answer to "reachable reliably and permissibly" is no.** The only live
     source is the CDN feed. It refuses a cloud host and a plain desktop request (82); the route that works
     sends a browser's headers from a home machine. A live view needs 600 to 900 requests a game. NBA.com's
     terms, section 9 condition 6, rule out a product that presents a live or near-live play-by-play account
     (74). Written up in `docs/live-mode.md`.
283. **A local-only live mode was not built either.** It would be sustained, disguised polling at several
     hundred times the nightly log's rate, and nothing here may call nba.com to test it. The roadmap's own
     instruction for a "no" is to stop and build the fallback.
284. **"live mode" stays in the manifest's `not_built` list**, because it is not built. The Method page now
     says why in three short cards, and no longer says "yet".

### The fallback: replay as live
285. **It is a mode of the Replay view, in the browser, with no service.** The replay file already holds each
     possession's numbers as the model had them before it started. Playing it forward means showing one
     possession in progress, holding its result back for a wait, and never opening anything after it. A
     service that drip-fed the same file would add a moving part and nothing a reader could see.
286. **No contract change.** Nothing new is read. The contract stays 1.8.
287. **Three paces.** By the game clock (a possession waits as long as it took off the clock, between 3 and 35
     seconds, and its result stays up 3 seconds), four times faster, and two seconds a possession. Four times
     faster is the default: a real pace makes a demonstration of 200 possessions two hours long.
288. **The future is locked, the past is not.** The slider and Next stop at the possession in progress.
     Earlier possessions can be reviewed while the game goes on, and one button returns to it.
289. **It starts from the possession on screen**, so a reader can scrub to the fourth quarter and play from
     there.
290. **Guessing works as live.** Picks made while a possession is in progress are scored when its result
     comes in. The "Show the model" button is hidden then, so the tally cannot give the result away early.
291. **A running count of top picks right, model against baseline, with its n**, and the same caution the
     guess tally carries: one game is far too few possessions to separate them.
292. **It pauses when the page is left** and has a Pause button, so nothing keeps updating unattended.
293. **The page says it is not live, every time it is on.**

### What "as live" rests on
294. **The segmenter was checked on games cut off partway**, which the roadmap asks for only if live mode is
     built. It is here because replay as live makes the same claim: these are the possessions a segmenter fed
     the game action by action would have produced. `tendency/prefix.py`, `python -m tendency cut-check`.
295. **Result: 2,000 cuts in 1,549 real games, 207,309 possessions over by their cut, none changed afterward,
     and no cut stopped the segmenter.** On the synthetic sample, 200 cuts and 20,298 possessions, none
     changed; that run is the test in CI.
296. **A possession is "before the cut" when its last action is inside the piece**, by position in the feed's
     own order. Action numbers are not in that order in real files; a first version of the check that
     compared by action number reported 299 false differences.
297. **One rule reads the whole game, and it is now a parameter.** Whether a feed stamps rebounds with the
     shot's clock is decided from at least ten rebounds (116). Early in a live-feed game the segmenter, left
     to work it out, gets it wrong (13 of 115 cuts), and the tempo labels move three seconds. `segment_game`
     takes `untimed`; None keeps the old behaviour exactly, and every existing caller passes nothing.
298. **Not checked on a game in progress:** the dead-ball table and the coach-decision heads. The Replay view
     shows neither.
299. **No new dependency.**

## Step 3.5: the write-up (2026-12-03)
300. **The article is `docs/write-up.md`, a first draft of 1,954 words** in the eight parts the roadmap lists.
     No draft was pasted, so this is the first one, and it is written in the author's first person.
301. **"The current export" is the four-season one built on 2026-11-28** (`data/real_export`, contract 1.8,
     3,931 games). Its held-out sets are the last 738 games of 2025-26 and the 241 games of 2026-27. The
     README's results table is from the three-season build, whose held-out season is the whole of 2025-26, so
     the article's figures differ from the README's in the third or fourth decimal. Both say the same thing.
     The article uses one export throughout and says which.
302. **Half-season checks in that export are still on 2025-26**, the latest complete season, as instructed.
     The 241 games of 2026-27 were not split.
303. **A sentence is marked `[unsure: ...]` when it rests on something that is not in a current file or that
     was not checked for this draft.** Seven are marked: two descriptions of prior work known from the
     brief's one-line notes, three figures about past leaks and a replaced baseline whose earlier scores no
     longer exist anywhere, and the state of the pregame log, which lives in a checkout this work may not read.
304. **Two counts come from the possession table, not the export, and the article says so**: games whose
     points add up to the final score, and possessions with five a side.
305. **Every other number was checked by script** against the export's own files after the draft was
     written; the only figures not found there were dates, list numbers, interval levels and the marked ones.
306. **No team or player is named**, by the brief's rule to show the league-wide picture and not single one out.
307. **Prior work is credited for what it did**: HoopsOracle for next-shooter prediction from the same feed;
     Cervone and colleagues for expected possession value from tracking; the SportVU classifiers for
     coverage. The article claims the checking, not insight teams lack.
308. **The ask box and the written summaries are left out of the article.** The roadmap's structure has no
     place for them and the word limit is tight.
309. **Found while checking the numbers: one game does not reconcile.** In game 0022600101 (2026-27, live
     feed) the file's last action in feed order is a period-one end marker, so the recorded final score reads
     34 to 33 where the boxscore says 108 to 111, and the possessions total 106 to 111, two short for the home
     team. It is 1 game of 3,931. Not fixed here: the write-up step changes no code. Listed in NEXT.md.
