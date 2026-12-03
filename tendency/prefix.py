"""Step 3.4: does a game cut off partway segment like the same stretch of the whole game?

Live mode was not built (docs/live-mode.md). What is shown in its place plays a finished game forward
as if it were live, and that is only honest if a segmenter fed the game action by action would have
produced the same possessions. This module checks it: cut a finished game at a random action, segment
the piece, and compare every possession whose last action is inside the piece with the same possession
from the whole game. Every column has to match.

    python -m tendency cut-check --root data/real --cuts 200
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from . import cdn_fields as F
from .possessions import segment_game

MIN_ACTIONS = 20                      # a cut earlier than this is before the game has a possession to compare


def in_order(pbp: dict) -> list[dict]:
    """The actions in the order the segmenter reads them."""
    return sorted(pbp[F.GAME][F.ACTIONS], key=lambda a: (a.get(F.ORDER_NUMBER, a.get(F.ACTION_NUMBER, 0)), a.get(F.ACTION_NUMBER, 0)))


def cut(pbp: dict, k: int) -> dict:
    """The game as it stood after its first k actions."""
    return {F.GAME: {**pbp[F.GAME], F.ACTIONS: in_order(pbp)[:k]}}


def _same(a, b) -> bool:
    return a == b or (a != a and b != b)                   # two missing values are the same


def compare(pbp: dict, box: dict, k: int, full: list[dict] | None = None, info: dict | None = None) -> dict:
    """Segment the first k actions and compare with the whole game.

    Returns n (possessions that were over by the cut), changed (how many of them differ, or are missing),
    columns (which fields differed) and open (rows the piece has beyond those, for a possession still going).
    """
    if full is None or info is None:
        full, info = segment_game(pbp, box)
    where = {a[F.ACTION_NUMBER]: i for i, a in enumerate(in_order(pbp))}
    part, _ = segment_game(cut(pbp, k), box, untimed=bool(info["untimed_rebounds"]))     # which feed it is, is known before tip-off
    done = [r for r in full if where[r["end_action_number"]] < k]
    changed, columns = 0, set()
    for i, r in enumerate(done):
        diff = set(r) if i >= len(part) else {c for c in r if not _same(r[c], part[i][c])}
        changed += bool(diff)
        columns |= diff
    return {"n": len(done), "changed": changed, "columns": sorted(columns), "open": max(0, len(part) - len(done))}


def check(root: Path, n_cuts: int = 200, seed: int = 0, log=None) -> dict:
    """n_cuts random cuts over the raw games under root. Every cut picks a game, then an action in it."""
    files = sorted((Path(root) / "raw" / "pbp").glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no raw play-by-play under {Path(root) / 'raw' / 'pbp'}")
    rng = random.Random(seed)
    out = {"cuts": 0, "games": set(), "possessions": 0, "changed": 0, "cuts_with_a_change": 0, "columns": set(), "open": 0, "errors": []}
    for _ in range(n_cuts):
        f = rng.choice(files)
        pbp, box = json.loads(f.read_text()), json.loads((f.parent.parent / "box" / f.name).read_text())
        k = rng.randrange(MIN_ACTIONS, max(MIN_ACTIONS + 1, len(pbp[F.GAME][F.ACTIONS]) - 1))
        try:
            r = compare(pbp, box, k)
        except Exception as e:                              # a piece of a game must never stop the segmenter
            out["errors"].append(f"{f.stem} cut at {k}: {type(e).__name__}: {e}")
            continue
        out["cuts"] += 1
        out["games"].add(f.stem)
        out["possessions"] += r["n"]
        out["changed"] += r["changed"]
        out["cuts_with_a_change"] += bool(r["changed"])
        out["columns"] |= set(r["columns"])
        out["open"] += r["open"]
        if log and r["changed"]:
            log(f"  {f.stem} cut at action {k}: {r['changed']} of {r['n']} possessions differ in {', '.join(r['columns'][:6])}")
    out["games"], out["columns"] = len(out["games"]), sorted(out["columns"])
    return out


def describe(r: dict) -> str:
    head = (f"{r['cuts']} cuts in {r['games']} games: {r['possessions']:,} possessions were over by their cut, and "
            f"{r['changed']} of them came out differently from the whole game")
    tail = "." if not r["changed"] else f" (in {r['cuts_with_a_change']} cuts; fields: {', '.join(r['columns'][:8])})."
    err = f" {len(r['errors'])} cuts stopped the segmenter: {r['errors'][0]}" if r["errors"] else " No cut stopped the segmenter."
    return head + tail + err
