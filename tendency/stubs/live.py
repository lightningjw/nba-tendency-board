"""Live mode: looked at in step 3.4 and not built. docs/live-mode.md has the reasons.

The design, should the answer ever change (written consent from NBA.com, or a licensed feed): a small
service polls tonight's game, runs possessions.segment_game on the partial file with `untimed=True` (the
live feed stamps rebounds with the shot's clock), runs the frozen model, and serves the replay contract
for the game so far. The segmenter already follows a game in progress (tendency/prefix.py). What is in the
app instead is "Play as live" in the Replay view: a finished game played forward on a timer.
"""
from . import NotBuilt


def serve_live(game_id: str):
    raise NotBuilt("Live mode", "Phase 3")
