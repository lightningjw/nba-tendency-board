"""Step 3.4: live mode was not built. These check what stands in for it: a game cut off partway segments like the whole game."""
from __future__ import annotations

import copy
import json
import random

import pytest

from tendency import cdn_fields as F
from tendency import prefix
from tendency.__main__ import main
from tendency.possessions import segment_game


def _game(root, i=0):
    f = sorted((root / "raw" / "pbp").glob("*.json"))[i]
    return json.loads(f.read_text()), json.loads((root / "raw" / "box" / f.name).read_text())


def test_possessions_before_a_cut_never_change_at_200_random_cut_points(synth_run):
    res = prefix.check(synth_run["root"], n_cuts=200, seed=11)
    assert res["cuts"] == 200 and res["errors"] == [] and res["games"] > 50
    assert res["possessions"] > 10_000 and res["changed"] == 0 and res["columns"] == []
    assert "0 of them came out differently" in prefix.describe(res) and "No cut stopped the segmenter" in prefix.describe(res)


def test_a_game_in_progress_is_tolerated_at_every_cut_of_one_game(synth_run):
    """Every cut point of one game, so an open possession, an unfinished period and a cut between free throws are all in it."""
    pbp, box = _game(synth_run["root"])
    full, info = segment_game(pbp, box)
    n = len(pbp[F.GAME][F.ACTIONS])
    seen = 0
    for k in range(1, n):
        try:
            r = prefix.compare(pbp, box, k, full, info)
        except Exception as e:                               # the first actions of a game hold no possession yet; that is the only excuse
            assert k < prefix.MIN_ACTIONS and "no possessions" in str(e), (k, e)
            continue
        assert r["changed"] == 0, (k, r)
        seen += r["n"]
    assert seen > 10_000
    assert prefix.compare(pbp, box, n, full, info) == {"n": len(full), "changed": 0, "columns": [], "open": 0}      # the whole game against itself


def test_a_change_before_the_cut_is_caught(synth_run):
    pbp, box = _game(synth_run["root"])
    full, info = segment_game(pbp, box)
    tampered = copy.deepcopy(full)
    tampered[3]["points"] += 1
    r = prefix.compare(pbp, box, len(pbp[F.GAME][F.ACTIONS]) // 2, tampered, info)
    assert r["changed"] == 1 and r["columns"] == ["points"]


def test_the_one_whole_game_rule_has_to_be_stated_for_a_game_in_progress(synth_run):
    """The live feed stamps a defensive rebound with the missed shot's clock. The segmenter decides that from the whole game,
    so early in a game it cannot know. Told which feed it is reading, the possessions before a cut are the same."""
    pbp, box = _game(synth_run["root"])
    acts = prefix.in_order(pbp)
    for prev, a in zip(acts, acts[1:]):                      # restamp this game the way the live feed does
        if str(a.get(F.ACTION_TYPE)).lower() == F.T_REBOUND and str(prev.get(F.ACTION_TYPE)).lower() in (F.T_2PT, F.T_3PT):
            a[F.CLOCK] = prev[F.CLOCK]
    live = {F.GAME: {**pbp[F.GAME], F.ACTIONS: acts}}
    full, info = segment_game(live, box)
    assert info["untimed_rebounds"] is True
    assert segment_game(live, box, untimed=True)[0] == full and segment_game(live, box, untimed=None)[0] == full
    rng = random.Random(3)
    early = [rng.randrange(prefix.MIN_ACTIONS, 60) for _ in range(20)]
    guessed = 0
    for k in early:
        assert prefix.compare(live, box, k, full, info)["changed"] == 0                       # stated: nothing moves
        part, part_info = segment_game(prefix.cut(live, k), box)                                # left to work it out from a few minutes of play
        guessed += part_info["untimed_rebounds"] is False and any(
            a["secs_to_first_action"] != b["secs_to_first_action"] for a, b in zip(full, part[:-1]))
    assert guessed > 0                                        # which is why the rule is a parameter


def test_the_command(synth_run, capsys):
    assert main(["cut-check", "--root", str(synth_run["root"]), "--cuts", "25", "--seed", "4"]) == 0
    assert "25 cuts in" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        prefix.check(synth_run["root"] / "nowhere")


def test_live_mode_is_still_listed_as_not_built(synth_run):
    man = json.loads((synth_run["out"] / "manifest.json").read_text())
    assert man["not_built"] == ["live mode"]
    from tendency.stubs import NotBuilt
    from tendency.stubs.live import serve_live
    with pytest.raises(NotBuilt):
        serve_live("0022600001")
