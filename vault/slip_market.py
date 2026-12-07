"""Market ratings for Bet Slip's NCAAB model: team strengths read off the betting market itself.

For each game day, solve every team's rating from the DraftKings closing lines of games already played this season
(nothing from that day or later, so no hindsight). Recent games count more (half-weight every 45 days).
  spread rating: closing spread = home rating - away rating + home court (3 pts, 0 at neutral sites)
  total rating:  closing total  = league average + home team's scoring effect + away team's
A game gets these as two extra inputs to the fair line (alongside our own ratings) once both teams have lined
games this season and the season has at least MIN_PRIOR of them; before that it uses our ratings alone.
In the walk-forward test (2023-24 on) this took our number from 2.74 to 2.02 pts off the closing spread and
3.40 to 2.74 off the closing total."""
from collections import defaultdict
from datetime import date

import numpy as np

HCA = 3.0          # home court used only to put closing spreads on a neutral footing
LAM = 2.0          # ridge pull toward average (in games)
HALF_LIFE = 45.0   # days
MIN_PRIOR = 300    # lined games this season before the ratings are used


def season_of(d):
    y, m = int(d[:4]), int(d[5:7])
    return y + 1 if m >= 8 else y


def _lined(games):
    out = []
    for g in games:
        c = g.get("close") or {}
        sp, tt = c.get("spread"), c.get("total")
        if sp and tt and sp[0] is not None and tt[0] is not None:
            out.append(g)
    return sorted(out, key=lambda g: g["start"])


def snapshot(prev, d):
    """Ratings as of the morning of day d from the games in prev (all before d, same season)."""
    teams = sorted({g[s]["id"] for g in prev for s in ("home", "away")})
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    A, b = np.eye(n) * LAM, np.zeros(n)
    At, bt = np.eye(n) * LAM, np.zeros(n)
    dd = date.fromisoformat(d)
    rows = []
    for g in prev:
        w = 0.5 ** ((dd - date.fromisoformat(g["start"][:10])).days / HALF_LIFE)
        h, a = ix[g["home"]["id"]], ix[g["away"]["id"]]
        y = -g["close"]["spread"][0] - (0.0 if g.get("neutral") else HCA)
        A[h, h] += w; A[a, a] += w; A[h, a] -= w; A[a, h] -= w
        b[h] += w * y; b[a] -= w * y
        rows.append((h, a, g["close"]["total"][0], w))
    r = np.linalg.solve(A, b)
    lg = float(np.average([x[2] for x in rows], weights=[x[3] for x in rows]))
    for h, a, t, w in rows:
        y = t - lg
        At[h, h] += w; At[a, a] += w; At[h, a] += w; At[a, h] += w
        bt[h] += w * y; bt[a] += w * y
    rt = np.linalg.solve(At, bt)
    return dict(ix=ix, r=r, rt=rt, lg=lg)


def attach(games, pre, days=None):
    """Adds r['mkt'] = [margin, total] (market-implied, neutral court) to each game's ratings in pre.
    days: only these game days (default: every day with a game)."""
    lined = _lined(games)
    by_season = defaultdict(list)
    for g in lined:
        by_season[season_of(g["start"][:10])].append(g)
    by_day = defaultdict(list)
    for g in games:
        if g["id"] in pre:
            by_day[g["start"][:10]].append(g)
    n = 0
    for d in sorted(by_day):
        if days is not None and d not in days:
            continue
        prev = [g for g in by_season.get(season_of(d), []) if g["start"][:10] < d]
        if len(prev) < MIN_PRIOR:
            continue
        s = snapshot(prev, d)
        for g in by_day[d]:
            i, j = s["ix"].get(g["home"]["id"]), s["ix"].get(g["away"]["id"])
            if i is None or j is None:
                continue
            pre[g["id"]] = dict(pre[g["id"]], mkt=[round(float(s["r"][i] - s["r"][j]), 3), round(float(s["lg"] + s["rt"][i] + s["rt"][j]), 3)])
            n += 1
    return n
