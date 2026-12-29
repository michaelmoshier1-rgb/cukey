"""Market agreement on every game: does the line move toward our models?

For every game in each Bet Slip market (NCAAB spreads and totals, NHL totals, ATP Challenger, WTA 125), bet or not:
  1. the first line we see (the open, snaps[0]) gets the model's call, made with what was known then:
     the side, and how far our number is from that line (points; moneylines: the predicted move in win-% points)
  2. at the close we measure how far the line moved toward that side. NCAAB: points. NHL totals and moneylines:
     win-% points, with the price counted - our side's no-vig chance at the opening number, restated from the close
     (so o5.5 -130 going to o6.5 +160 counts only as the small move it really is, not a full goal)
     and the CLV a bet at the open would have had
Only games whose first line we saw after tracking began (data/slip/agree.json "from"), plus every game on the day
tracking began (DAY0, filled in even if it had already finished: its opener vs its close, with the model as it stood).
Each market's strength:
  trust     how much of our edge the market moves to (the fitted share of our gap / predicted move that the line
            actually travels toward us, less one standard error, 0-100%): how much weight our number deserves
            against the market's
  strength  how sure we are that the move toward us is real and not luck (one-sided test on the average move)"""
import math
import os
from collections import defaultdict
from datetime import timedelta

import numpy as np

from . import config as C
from .reversed_lines import reversed_open
from .model import clv_of, cur_of, norm, predict_live, side_q
from .util import am_prob, load, ncdf, parse_t, save

VERSION = 2      # v2: NHL totals measured in win-% (price included), not goals

P = os.path.join(C.DATA, "slip", "agree.json")
# bands of how strong the call was: NCAAB by our gap to the opening line (points; the last band is where we bet),
# Cukey's markets by the expected CLV it gave the opening line (the last band clears the bet bar)
GAP_BANDS = {"spread": [(0, 2, "0-2 pts"), (2, 3.5, "2-3.5 pts"), (3.5, 5, "3.5-5 pts (bet zone)"), (5, None, "5+ pts (bet zone)")],
             "total": [(0, 2, "0-2 pts"), (2, 4, "2-4 pts"), (4, 4.5, "4-4.5 pts"), (4.5, 6.5, "4.5-6.5 pts (bet zone)"), (6.5, None, "6.5+ pts (bet zone)")]}
EXP_BANDS = [(None, 0.0, "Below 0%"), (0.0, C.EDGE_MIN_EXP_CLV, f"0-{C.EDGE_MIN_EXP_CLV * 100:g}%"), (C.EDGE_MIN_EXP_CLV, None, f"{C.EDGE_MIN_EXP_CLV * 100:g}%+ (bet zone)")]


FROM = "2026-12-07T00:00-05:00"    # tracking began: every opener we've seen since the start of Dec 7
DAY0 = "2026-12-07"                # ... and every game played that day, finished or not


def start(now):
    a = load(P, {})
    a.setdefault("from", FROM)
    a.setdefault("day0", DAY0)
    a.setdefault("calls", {})
    if a.get("v") != VERSION:              # re-track NHL totals in the new units (today's games are refilled)
        for k in [k for k, c in a["calls"].items() if c["sport"] != "ncaab" and c["mkt"] != "ml"]:
            a["calls"].pop(k)
        a["v"] = VERSION
    return a


def _new(a, sp, g):
    s = (g.get("snaps") or [None])[0]
    if not s:
        return False
    if g["start"][:10] == a.get("day0"):
        return True
    return g.get("state") == "pre" and s[0] >= a["from"]


def _put(a, sp, g, mk, side, edge, cur, extra=None):
    k = f"{sp}|{g['id']}|{mk}"
    a["calls"][k] = dict(sport=sp, gid=g["id"], mkt=mk, at=g["snaps"][0][0], start=g["start"], side=side, edge=round(float(edge), 3),
                         open=cur, close=None, toward=None, clv=None, game=f"{g['away']['abbr']} @ {g['home']['abbr']}", **(extra or {}))


def track_cukey(a, sp, mk, games, model, ratings, fm):
    """Cukey's line-movement model, called at the open: what it predicted the line would do from there."""
    if not model or not model.get("weights"):
        return 0
    n = 0
    for g in games:
        k = f"{sp}|{g['id']}|{mk}"
        if k in a["calls"] or not _new(a, sp, g):
            continue
        s0 = g["snaps"][0]
        if not cur_of(s0, mk):
            continue
        p = predict_live(dict(g, snaps=[s0], first_seen=s0[0]), sp, mk, model, (ratings or {}).get(g["id"]), parse_t(s0[0]), fm, cp="open")
        if not p:
            continue
        edge = abs(p["pred"])
        if mk != "ml":                      # predicted move as win-% points for our side (price included)
            be, q0 = am_prob(p["price"]), side_q(mk, p["cur"], p["side"])
            if p["exp_clv"] is None or be is None or q0 is None:
                continue
            edge = max(0.0, (p["exp_clv"] + be - q0) * 100)
        _put(a, sp, g, mk, p["side"], edge, p["cur"], dict(exp_clv=p["exp_clv"]))
        n += 1
    return n


def grade(a, by_id):
    for c in a["calls"].values():
        g = by_id.get((c["sport"], c["gid"])) if c["close"] is None or c["mkt"] == "spread" else None
        if g and c["mkt"] == "spread" and not c.get("reversed") and reversed_open(g):
            c.update(reversed=True, toward=None, clv=None)      # the feed had the teams swapped: not a line move
        if c["close"] is not None or c.get("reversed"):
            continue
        if not g or g.get("state") == "pre":
            continue
        cl = norm(c["mkt"], (g.get("close") or {}).get(c["mkt"]))
        if not cl or cl[1] is None or cl[2] is None:
            continue
        op = c["open"]
        cv = clv_of(c["mkt"], c["sport"], c["side"], op, cl)
        if c["sport"] != "ncaab" and c["mkt"] != "ml":   # no-vig chance at the opening number: close (restated) vs open
            be, q0 = am_prob(op[1] if c["side"] in ("home", "over") else op[2]), side_q(c["mkt"], op, c["side"])
            if cv is None or be is None or q0 is None:
                continue
            tw = (cv + be - q0) * 100
        elif c["mkt"] == "ml":
            q0, q1 = side_q("ml", op, c["side"]), side_q("ml", cl, c["side"])
            tw = None if q0 is None or q1 is None else (q1 - q0) * 100
        else:
            if cl[0] is None or op[0] is None:
                continue
            tw = (cl[0] - op[0]) * (-1 if c["side"] in ("home", "under") else 1)
        c.update(close=cl, toward=round(tw, 3) if tw is not None else None, clv=round(cv, 4) if cv is not None else None)


def prune(a, now):
    """Keep a season's worth: calls older than 400 days go."""
    cut = (now - timedelta(days=400)).isoformat(timespec="minutes")
    for k in [k for k, c in a["calls"].items() if c["start"] < cut]:
        a["calls"].pop(k)


def _band_of(sp, mk, c):
    if sp == "ncaab":
        lab = next((lab for lo, hi, lab in GAP_BANDS[mk] if lo <= c["edge"] < (hi or 1e9)), None)
        if lab and "bet zone" in lab and c.get("elig") is False:
            return "Not bettable"         # far enough from the line, but not a game we bet (too few games, or a 20+ pt spread)
        return lab
    e = c.get("exp_clv")
    if e is None:
        return None
    return next((lab for lo, hi, lab in EXP_BANDS if (lo is None or e >= lo) and (hi is None or e < hi)), None)


def stats(a, sp, mk):
    """Agreement for one market from every graded call."""
    cs = sorted([c for c in a["calls"].values() if c["sport"] == sp and c["mkt"] == mk and c["toward"] is not None], key=lambda c: c["start"])
    pending = sum(1 for c in a["calls"].values() if c["sport"] == sp and c["mkt"] == mk and c["toward"] is None and not c.get("reversed"))

    def summ(v):
        t = [c["toward"] for c in v]
        mv = [x for x in t if abs(x) > 1e-9]
        cl = [c["clv"] for c in v if c["clv"] is not None]
        ed = [c["edge"] for c in v]
        n = len(t)
        ee = sum(e * e for e in ed)
        tr = None                       # line move toward us per point of our edge, less one standard error (so noise
        if ee > 0 and n >= 3:           # or tiny edges can't pass for trust)
            sl = sum(e * x for e, x in zip(ed, t)) / ee
            se_sl = math.sqrt(sum((x - sl * e) ** 2 for e, x in zip(ed, t)) / (n - 1) / ee)
            tr = sl - se_sl
        m = float(np.mean(t)) if n else None
        se = float(np.std(t, ddof=1) / math.sqrt(n)) if n > 2 else None
        return dict(games=n, toward=round(sum(1 for x in mv if x > 0) / len(mv), 3) if mv else None,
                    away=round(sum(1 for x in mv if x < 0) / len(mv), 3) if mv else None,
                    still=round(1 - len(mv) / n, 3) if n else None,
                    move=round(m, 3) if m is not None else None,
                    conv=round(m / float(np.mean(ed)), 3) if sp == "ncaab" and n and np.mean(ed) > 0 else None,
                    clv=round(float(np.mean(cl)), 4) if cl else None,
                    p=round(ncdf(m / se), 4) if se else None,
                    trust=round(min(1.0, max(0.0, tr)), 3) if tr is not None else None)
    out = summ(cs)
    out["pending"] = pending
    bands = []
    labs = [lab for _, _, lab in (GAP_BANDS[mk] if sp == "ncaab" else EXP_BANDS)] + (["Not bettable"] if sp == "ncaab" else [])
    for lab in labs:
        v = [c for c in cs if _band_of(sp, mk, c) == lab]
        if v:
            bands.append(dict(label=lab, **summ(v)))
    out["bands"] = bands
    out["unit"] = "pts" if sp == "ncaab" else "win %"
    daily, run, by_d = [], [], defaultdict(list)
    for c in cs:
        by_d[c["start"][:10]].append(c)
    for d in sorted(by_d):
        run += by_d[d]
        s = summ(run)
        daily.append(dict(d=d, n=len(by_d[d]), games=s["games"], p=s["p"], trust=s["trust"], move=s["move"], toward=s["toward"]))
    out["daily"] = daily[-400:]
    return out
