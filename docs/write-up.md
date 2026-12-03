# What public play-by-play can say about the next possession, and how far to trust it

*First draft, 2026-12-03. A sentence followed by **[unsure: ...]** is one I could not fully stand behind; the
note says why. Numbers come from the export of 2026-11-28 unless the last section says otherwise.*

## The question

Before an NBA possession starts, can public play-by-play say anything useful about how it will go: who
finishes it, how it ends, where the shot comes from, what kind of shot it is, and how early it comes? And can
the same possessions be turned into scouting-style tendencies, such as "more corner threes after timeouts
than this team's other possessions predict", that still hold on games not yet played?

I built both on 3,931 regular-season games, from 2023-24 through November 22 of 2026-27: 787,014 possessions.
Predicting the next shooter is not new. HoopsOracle does it possession by possession from the same feed and
scores itself on Brier score and calibration error. **[unsure: described from its README as summarised in my
project notes; I have not run it.]** So the question I cared about was narrower. Once every prediction is set
against a simple baseline on games the model never saw, and every number carries its uncertainty, how much is
left?

The answer is: a little, and reliably. A team with tracking and video has richer labels than anything here.
What I would put forward is the checking.

## What play-by-play can and cannot label

The feed records how a possession ended and who was on the floor. From that I label six things:

- the finisher, and the ending (shot, foul drawn, turnover);
- the shot's zone, in five areas;
- the shot's style, which is the scorer's own word for it ("driving", "pullup", "cutting"), defined on 592,317
  possessions, 75.3% of them;
- whether a made basket was assisted, defined on the 41.7% that end in one;
- how many seconds passed before the first shot, turnover or trip to the line, and from that an early, middle
  or late label, defined on 96.4%.

It does not record the play that was called, the coverage, who guarded whom, or where anyone stood. Nothing
in the project predicts or implies those. Coverage has been classified, but from tracking: a 2025 paper in
Scientific Reports classifies switches and traps from SportVU data, and earlier work recognised pick-and-roll
defenses the same way. **[unsure: I know these from a one-line note in my brief and have not read them
closely enough to describe their methods or accuracy.]** The "defense" rows in my team reports are a proxy
from outcomes: what opponents did against a team, set beside what those opponents usually do. They name no
scheme.

## Segmentation, and seven assumptions the real feed broke

Everything rests on cutting a game into possessions. I wrote the segmenter against synthetic games in the
feed's documented shape, then ran it on real seasons. Seven things I had assumed were wrong:

1. Substitutions between periods arrive before the period's start event. I was dropping them.
2. Four kinds of free throw leave the ball with the shooting team (flagrant, clear-path, transition take,
   away-from-play). I was ending the possession.
3. From 2025-26 an end-of-period heave is its own action type, with no shooter.
4. A buzzer shot followed by a team rebound as time expired was being relabeled "period ended".
5. Technical free throws shot between periods were lost, which left ten games a point short.
6. The penalty rule was missing the last-two-minutes and overtime thresholds, and counted double fouls.
7. The "after a timeout" flag leaked the outcome. The next section is about that one.

After the fixes, possession points add up to the final score in 3,930 of 3,931 games. The exception is one
2026-27 game from the live feed, two points short for the home team, which I have not yet explained. Twenty
changes of possession in 787,014 are ones the segmenter cannot account for, and lineups reconstruct to five
a side on all but 25 possessions.

The live feed also turned out to differ from the season archives: it has no shot area, and in all 241 games of
2026-27 it stamps a defensive rebound with the missed shot's clock. Both are handled game by game.

## The leak that was found, and what it cost

The flag for "this possession follows a timeout" was read at the wrong moment. A timeout called between a
shooting foul and its free throws marked a possession whose ending was already decided: a foul drawn. The
ending-type model learned to use it.

The fix was to read every piece of context at the event that decides the possession, never later. It cost
the ending-type model about a quarter of its lift over the baseline. **[unsure: "about a quarter" is from my
notes at the time; the score before the fix is not in the current export, so I cannot restate it with an
interval.]** The size of that loss is the evidence that it was a real leak.

The same kind of mistake came back twice. The tempo model was reading context from just before the deciding
event, and for "when does it happen" that is a leak by construction, because a timeout in the middle of a
possession says time has passed. And a transformer I tried first "beat" the trees on tempo only because it
had been handed inputs the trees had not. **[unsure: both are from the decision log; neither earlier result
is in the current export.]** What catches these is a test that scrambles everything after a possession
starts and asserts that its features do not change.

## Baselines and results

Each prediction has a baseline built only from earlier games: usage shares among the five on the floor for
the finisher; the offense's season-to-date shares, shrunk toward the league's, for the ending and the shot
zone; the lineup's style mix, shifted by how the possession started, for shot style; and the offense's early,
middle and late mix on possessions that started the same way, for tempo. The models are gradient-boosted
trees that start from the baseline's odds and learn corrections from clock, score, fouls, timeouts, lineup
and what has happened so far in the game.

Games are split by game and by season, never by possession. The models trained on 2,952 games. They were
tested on the last 738 games of 2025-26, and on 241 games of 2026-27, a season no model saw and which arrived
through a different feed. The table is the model's log-loss minus the baseline's, so lower is better, with a
95% interval from resampling whole games.

| Prediction | Late 2025-26 (738 games) | 2026-27 so far (241 games) | Top pick right in 2026-27, model vs baseline |
|---|---|---|---|
| Who finishes | −0.0043 (−0.0048 to −0.0039), 144,768 possessions | −0.0050 (−0.0057 to −0.0043), 47,132 | 29.0% vs 28.8% |
| How it ends | −0.0116 (−0.0125 to −0.0108), 145,831 | −0.0151 (−0.0168 to −0.0136), 47,525 | 74.4% vs 74.1% |
| Where the shot comes from | −0.0210 (−0.0225 to −0.0194), 110,756 | −0.0241 (−0.0278 to −0.0210), 35,237 | 34.9% vs 32.1% |
| What kind of shot it is | −0.0183 (−0.0197 to −0.0169), 110,756 | −0.0183 (−0.0207 to −0.0159), 35,237 | 30.5% vs 29.9% |
| How early the first action comes | −0.0296 (−0.0310 to −0.0282), 142,541 | −0.0300 (−0.0325 to −0.0273), 46,374 | 53.2% vs 50.9% |

Read these as small. Every interval is clear of zero and the two splits agree, so the lift is real. It is
also under one point of top-pick accuracy for three of the five predictions and under three for the other
two. Once you know who is on the floor, the next possession is mostly noise.

Several things lost, and they are worth as much as what won:

- **A transformer lost to the trees on four of five predictions.** A small causal transformer over the game's
  earlier possessions was behind the trees on the finisher and the ending in both splits, level on shot zone,
  and behind or level on tempo. It is ahead only on shot style, where the trees trail it by 0.0037 (0.0027 to
  0.0048) and 0.0052 (0.0030 to 0.0071), so it is used for that one prediction.
- **My first shot-style baseline was too easy.** Replacing it with one that knows how the possession started
  took away most of the model's apparent lift. **[unsure: the size, 85% in my notes, was measured on an
  earlier three-season build and is not in the current export.]**
- **Defense rows for single lineups and players did no better than the team's own row** at predicting the
  second half of a season: for players' shot zones, −0.000021 (−0.000043 to +0.000001) on 2,100 cells. No
  report shows them.
- **The hot hand does not pay.** After a make, the same player finishes his team's next possession more
  often than after a miss: +4.7 percentage points (4.5 to 5.0) on 541,792 possessions. The possession itself
  scores no differently: +0.001 points (−0.006 to +0.008).

The same scoring was applied to three decisions coaches make at stoppages. Those models beat their baselines
too (timeouts: −0.0284, −0.0295 to −0.0274, on 153,453 stoppages). They describe what coaches did, not what
a coach should have done.

## The tendency layer, and how its intervals were validated

A tendency is a deviation from a baseline in a defined situation: a team's rate against the league, its rate
in a situation against its own other possessions, or a player's share of finishes against what his usage and
the four teammates on the floor predict. The layer is a hierarchical logit fitted by empirical Bayes, so a
small sample is pulled toward its baseline by an amount estimated from how much teams and players really
differ. Rows are ranked by the probability that the deviation is larger than one percentage point, not by
the point estimate.

The check: fit on the first 615 games of 2025-26, predict the last 615, on 5,815 team cells (5,174,871
trials) and 2,644 player cells (737,144 trials).

- **Accuracy.** On team rows the model is level with the simple shrinkage it replaced: +0.000003 in log-loss
  (−0.000003 to +0.000009). On player rows it is ahead, −0.00074 (−0.00084 to −0.00065), because it accounts
  for who else is on the floor.
- **Intervals.** As fitted, 90% intervals held only 79.8% of the second-half team rates and 85.8% of the
  player ones. Splitting the same season by alternating games, with no time between the halves, gives 89.6%
  and 91.5%. So the shortfall is teams changing during a season, not the arithmetic. How much they change was
  measured on the season before (a spread of about 0.12 on the logit scale for team rates, roughly two
  percentage points at a 25% rate) and added to every interval. With it, coverage is 90.0% and 89.8%.
- **Selection.** A report shows ten rows out of a few hundred, and picking favours the lucky ones. For the
  293 rows the first half would have put on a report, 90% intervals held 68.6% as fitted and 87.0% with the
  drift term. That is still short of 90%, and nothing corrects for it yet.

## What I would do with tracking data that I cannot do here

- **Label the coverage, not a proxy for it**, as the SportVU classifiers do. My defense rows can say
  opponents took fewer shots at the rim; they cannot say why.
- **Separate shot quality from shot location.** With defender distance, "more rim attempts after a timeout"
  could be told apart from "better rim attempts".
- **Weigh a tendency by what it is worth.** Cervone and colleagues' multiresolution model estimates the
  expected value of a possession moment by moment from tracking. With that, a tendency could be ranked by
  points and not only by how often it happens.
- **Measure tempo directly.** Here "early" means a first shot, turnover or foul within eight seconds; tracking
  has the moment the ball crosses half court.
- **Attribute defense to defenders.** With who guarded whom, a defensive row could be about a matchup and not
  about a team's possessions as a whole.

None of this is a gap for a team: teams with tracking vendors already have it. It is what this project
cannot see.

## Limits

- **Retrospective.** Every number above was computed after the games were played. A pregame log that names a
  frozen model by its hash before tip-off is built, but nothing from it is in this export. **[unsure: the log
  has been running in the project's main checkout since late November; this export was built in a separate
  working copy, and I have not checked how many nights the log holds.]**
- **Small lifts over modest baselines.** The shot-zone baseline knows nothing about the lineup, which probably
  flatters that prediction. A lineup-weighted baseline is the tougher test and is not built.
- **Labels are a scorer's words.** Nobody audited shot style against video.
- **Lineups are inferred** from starters and substitutions; in the archives the starters are the first five
  players to act.
- **Tendencies were validated across half-seasons, in one league.** A report fifteen games into a season is
  mostly prior, and the rows a report shows are covered 87% of the time, not 90%.
- **One short season of the live feed.** 241 games is the only test of the path a nightly run would use.
- **Nothing real is published.** On my reading NBA.com's terms rule out publishing play-by-play, so the public
  app runs on simulated games, and a live mode was looked at and not built.

## Where the numbers come from

Every figure is from the export of 2026-11-28 (four seasons, contract 1.8), with these exceptions:

- "3,930 of 3,931 games" and "all but 25 possessions" were counted from the possession table that export was
  built from. The export itself carries the 20 unexplained changes of possession.
- The costs of the leaks and of the first shot-style baseline are from the decision log. The earlier, leaky
  scores are not in any current file, and each sentence that relies on one is marked.
