"""Bet Slip: NCAAB spreads and totals, rated from scratch, bet early, and timed to wherever the data says CLV is best.

Every run (15 min):
  1. ratings (slip_ratings): KenPom-style efficiency, Elo, luck, strength of schedule, team-specific home court,
     rest, injuries - rebuilt day by day so nothing uses hindsight. Plus market ratings (slip_market): team
     strengths solved from this season's earlier closing lines
  2. fair line: a ridge regression that learns what each of those is worth in points (refit daily on every
     finished game; weekly walk-forward for the honest test). Games without market ratings yet (early season)
     use a second fit on our ratings alone
  3. lock: every 15-minute scan outside midnight-8am ET. The moment our number is far enough from DraftKings'
     (and both teams have played enough), the bet locks at the line on the board: 1 unit. Openers only: the line
     must still be its opener (same number, price within 2% win probability), or it never locks. One bet per side of a line.
     Adaptive (vault/adapt.py): once the market-agreement record has enough games behind it, the minimum gap, the
     weight of each part of our number, and the bet size (by expected CLV) adjust to it. Until then: exactly as set.
  4. lock time: until the data says otherwise, the open (first line we see, usually the night before). Every
     finished game is replayed at every 15-minute point from the open to tip - "would we have bet here, and what
     CLV would it have got?" - and once one point is proven better than the open, that's the new lock time.
     Spreads and totals learn their own times. Time is measured from the open or back from tip, never clock time.
  5. grade, today's CLV, and docs/slip.json for the Bet Slip page (michaelmoshier1-rgb/bet-slip)
Bets and results start the day this went live; the model stats (confidence, market agreement) come from the
walk-forward test on every past game's opening line, and keep updating as games finish."""
import math
import os
from collections import defaultdict
from datetime import date, timedelta

import numpy as np

from . import adapt as AD, agree as AG, config as C, news, slip_market as SM, slip_ratings as SR
from .model import clv_of, clv_ev, cur_of, norm
from .reversed_lines import reversed_open, untrusted
from .util import am_dec, am_prob, load, ncdf, parse_t, save

SP = "ncaab"
DIR = os.path.join(C.DATA, "slip")
P_BETS, P_DEC, P_MODEL, P_HIST, P_TIME, P_STATE = (os.path.join(DIR, f) for f in
                                                   ("bets.json", "decided.json", "model.json", "history.json", "timing.json", "state.json"))
P_INTRA = os.path.join(DIR, "intraday")
OUT = os.path.join(C.DOCS, "slip.json")
PAGE = "https://michaelmoshier1-rgb.github.io/bet-slip/"

UNIT = 1.0
LIVE = {(SP, "spread"), (SP, "total")}   # markets that lock real bets (NCAAB totals live Dec 12, rebuilt model). Every other market is tracked: it still "locks" the bets
                          # it would have made (marked track=True, at the size it would bet), graded like the rest, but no alerts, no Plays,
                          # no Results: they show only on the Models tab, so we can see whether they earn a way back.
# NCAAB spread units by our gap to the line, from the walk-forward test's CLV by gap (1,675 bets, 2024-25 to now):
#   3.5-4 pts ~0%, 4-5 +0.3%, 5-6 +1.9%, 6-8 +4.1%, 8+ +7.2%. Range 1u (smallest edge) to 4u (biggest).
#   Dec 28, without spreads listed for the wrong team: 3-4 pts -0.4%, 4-5 0.0%, 5-6 +1.4%, 6-8 +2.5%, 8+ +5.0%.
# Dec 28: the same order of strength on a 1u-10u scale (was 1 / 1.5 / 2 / 3 / 4u). Walk-forward, without reversed lines: ROI
#   +8.2% vs +6.6% over 2024-25 to now (2024-25 +4.1 vs +2.0, 2025-26 +12.2 vs +10.8, 2026-27 -1.3 vs +0.5), about the same
#   drawdowns at the same total stake. 1u is worth less of the bankroll: kelly() divides by the average units per bet.
SPREAD_UNITS = [(8.0, 10.0), (6.5, 7.0), (5.5, 4.0), (4.5, 2.0), (0.0, 1.0)]


# NCAAB total units (tracked for now): walk-forward CLV by gap with recent form, Dec 12: 4-5 pts +1.4%, 5-6 +2.4%,
# 6-8 +3.6%, 8+ +5.6%.
TOTAL_UNITS = [(8.0, 8.0), (6.0, 6.0), (5.0, 2.0), (0.0, 1.0)]      # Dec 28: 1u-10u scale (was 1 / 1.5 / 2.5 / 3.5u)
RESIZE = {1.0: 1.0, 1.5: 2.0, 2.0: 4.0, 2.5: 6.0, 3.0: 7.0, 3.5: 8.0, 4.0: 10.0}     # old size -> new size, for bets already locked


def resize(bets):
    """One time (Dec 28): every locked bet moves to the 1u-10u scale at the strength it was locked with.
    Returns new average units / old average, to restate the Kelly share of bankroll per unit."""
    a = b_ = 0.0
    for b in bets.values():
        old = b.get("units") or 1.0
        new = RESIZE.get(old, old)
        a, b_ = a + old, b_ + new
        if b.get("profit") is not None:
            b["profit"] = round(b["profit"] * new / old, 4)
        b["units"] = new
    return b_ / a if a else 1.0


# Price in the gap (Dec 15). In the walk-forward test, an opener's juice on our side moves CLV by 0.26 (spreads) / 0.31
# (totals) per unit of break-even probability, against 0.012 / 0.010 per point of gap: so 1 point of gap = 4.7% / 3.2%
# of break-even. Sizing and the bet threshold now use the gap less what the price costs vs -110 (a -120 spread costs
# ~0.4 pts, a -105 one adds ~0.25). Same expected units in the test on ~5% fewer units risked (ROI +3.6 -> +3.8%
# spreads, +4.35 -> +4.6% totals).
PRICE_PTS = {"spread": 21.2, "total": 31.3}
BE110 = 110 / 210


def egap(mk, gap, price):
    p = am_prob(price)
    return gap if p is None else gap - (p - BE110) * PRICE_PTS[mk]


# Kelly unit size, recomputed every run (Dec 15). For each live market, the edge per bet (in win probability) is a
# blend of three estimates, each weighted by how precise it is (inverse variance):
#   backtest CLV for the gaps we bet (the prior; allowed to be off by KELLY_TAU either way),
#   live CLV (per-bet spread ~5%, so it firms up within a few dozen bets),
#   live results (win - break-even, per-bet spread ~50%: it barely moves the estimate until hundreds of bets).
# Full Kelly on a -110 bet is about 2.1 x edge; per unit that's 2.1 x edge / average units per bet. We stake
# KELLY_FRAC of it (half Kelly: ~75% of full Kelly's growth, far smaller drawdowns, and still growing if the true
# edge is half what we estimate), kept between 0.25% and 3% of bankroll. The page also caps a day's total stake at
# DAY_CAP of bankroll, since 4-8 bets go up at once.
KELLY_FRAC, KELLY_TAU, KELLY_MIN, KELLY_MAX, DAY_CAP = 0.5, 0.01, 0.0025, 0.03, 0.30


def kelly(models, bets):
    out, num, den = {}, 0.0, 0.0
    for mk in ("spread", "total"):
        if (SP, mk) not in LIVE:
            continue
        G = (models.get(mk) or {}).get("gaps") or []
        lo_bet = RULES[mk]["min_gap"]
        band = [(g, g["games"] * (0.5 if g["lo"] < lo_bet < (g["hi"] or 99) else 1.0)) for g in G
                if (g["hi"] or 99) > lo_bet and g.get("clv") is not None]
        if not band:
            continue
        n0 = sum(w for _, w in band)
        e0 = sum(g["clv"] * w for g, w in band) / n0
        u0 = sum(units_of(mk, max(g["lo"], lo_bet)) * w for g, w in band) / n0
        B = [b for b in bets.values() if b.get("sport") == SP and b.get("mkt") == mk and not b.get("track")]
        c = [b["clv"] for b in B if b.get("close_final") and b.get("clv") is not None]
        r = [(1.0 if b["result"] == "win" else 0.0) - am_prob(b["price"]) for b in B if b.get("result") in ("win", "loss")]
        sd_c = float(np.std(c)) if len(c) >= 10 else 0.05
        wts = [(e0, 1 / KELLY_TAU ** 2)]
        if c:
            wts.append((float(np.mean(c)), len(c) / max(sd_c, 0.02) ** 2))
        if r:
            wts.append((float(np.mean(r)), len(r) / 0.25))
        e = sum(v * w for v, w in wts) / sum(w for _, w in wts)
        se = (1 / sum(w for _, w in wts)) ** 0.5
        u = float(np.mean([b["units"] for b in B])) if len(B) >= 20 else u0
        f_unit = max(0.0, 2.1 * e / u)
        out[mk] = dict(edge=round(e, 4), se=round(se, 4), prior=round(e0, 4), live_clv=round(float(np.mean(c)), 4) if c else None,
                       live_n=len(c), results=round(float(np.mean(r)), 4) if r else None, results_n=len(r), avg_units=round(u, 2),
                       full_kelly_unit=round(f_unit, 4))
        nb = max(len(B), 1)
        num += f_unit * nb; den += nb
    full = num / den if den else 0.0
    pct = min(KELLY_MAX, max(KELLY_MIN, KELLY_FRAC * full))
    return dict(unit_pct=round(pct, 4), full=round(full, 4), frac=KELLY_FRAC, day_cap=DAY_CAP, markets=out)


def spread_units(gap):
    return next(u for lo, u in SPREAD_UNITS if gap >= lo)


def units_of(mk, gap):
    return next(u for lo, u in (SPREAD_UNITS if mk == "spread" else TOTAL_UNITS) if gap >= lo)
# a bet needs our number this far from the market (points) and both teams this many Division I games this season
RULES = {"spread": dict(min_games=4, min_gap=3.5), "total": dict(min_games=6, min_gap=4.0)}   # spreads 3.5+ pts once both teams have 4+ games, totals 4.0+ pts (re-centered) at 6+ games
# (Dec 12: with recent form added, totals CLV turns positive from a 3-pt gap; 4-4.5 pts was +1.3% in the walk-forward test)
MAX_SPREAD_LINE = 20.0   # no spread bets on lines of 20+ pts: those big dogs lost CLV in 2024-25 and 2025-26
TBIAS_DAYS = 30          # totals re-centered daily by our average gap to the opener over the last 30 days, so over/under leans
TBIAS = {"v": 0.0}       # split evenly (89% overs before; the test: +1.65% CLV a bet vs +1.40%)
RIDGE = 4.0
MIN_TRAIN = 2000
S_FEAT = [("hca", "Home court", "This home team's own home-court edge in points (0 at neutral sites)."),
          ("kp", "Efficiency", "KenPom-style margin: adjusted offense & defense per 100 possessions x expected possessions."),
          ("elo", "Elo", "Win/loss Elo with margin of victory, in points."),
          ("luck", "Luck", "Home minus away: actual win % minus Pythagorean win %. Lucky teams get faded."),
          ("sos", "Schedule", "Home minus away: average adjusted margin of opponents played."),
          ("rest", "Rest", "Home days of rest minus away (capped at 7)."),
          ("inj", "Injuries", "Away regulars out minus home, in starter-units (from ESPN injury reports).")]
T_FEAT = [("bias", "League scoring", "Baseline."),
          ("kp", "Efficiency total", "Both teams' adjusted offense vs the other's defense, at the expected tempo."),
          ("inj", "Injuries", "Regulars out on both teams, in starter-units."),
          ("tempo", "Tempo", "Expected possessions."),
          ("form", "Recent form", "Both teams' last 5 games: how far their actual totals ran over or under our efficiency total.")]
S_FEAT_M = S_FEAT + [("mkt", "Market rating", "Home minus away team strength, solved from this season's earlier closing spreads.")]
T_FEAT_M = T_FEAT + [("mkt", "Market total", "League total plus both teams' scoring effects, solved from this season's earlier closing totals.")]
MODEL_V = 5      # bump to force today's refit (5: spreads listed for the wrong team removed)

# lock-time grid (minutes): after the line opens, and before tip
OPEN_SLOTS = list(range(15, 24 * 60 + 1, 15))     # 15 min to 24 h after the estimated open (never at it)
TIP_SLOTS = list(range(24 * 60, 0, -15))          # 24 h to 15 min before tip (never before the estimated open + 15)
SLOTS = [f"o{m}" for m in OPEN_SLOTS] + [f"t{m}" for m in TIP_SLOTS]
DEFAULT_SLOT = "o15"     # until another time is proven: 15 minutes after most lines are usually up
OPEN_DEFAULT = -165      # until learned: 9:15 PM the night before (minutes from game-day midnight)
OPEN_MIN_SEEN = 30       # watched openings needed to estimate it
SLOT_MIN_N = 20          # picks a lock time needs before it's rated
TRUST_N = 100            # ... and before it can replace the default
TRUST_DAYS = 10          # ... over at least this many game days


# ---------------- features & fair line ----------------
def xs(g, r, inj):
    return [0.0 if g.get("neutral") else r["hca"], r["kp_margin"], r["elo"], r["luck"], r["sos"], r["rest"], inj[1] - inj[0]]


def xt(g, r, inj):
    return [1.0, r["kp_total"], inj[0] + inj[1], r["tempo"], r.get("form", 0.0)]


def xs_m(g, r, inj):
    return xs(g, r, inj) + [r["mkt"][0]]


def xt_m(g, r, inj):
    return xt(g, r, inj) + [r["mkt"][1]]


def _fit_all(rows):
    """Two fits: with market ratings (on games that have them) and ours alone (fallback)."""
    w = dict(spread=_fit([x["xs"] for x in rows], [x["ym"] for x in rows]), total=_fit([x["xt"] for x in rows], [x["yt"] for x in rows], True))
    mr = [x for x in rows if "xs_m" in x]
    if len(mr) >= MIN_TRAIN:
        w.update(spread_m=_fit([x["xs_m"] for x in mr], [x["ym"] for x in mr]), total_m=_fit([x["xt_m"] for x in mr], [x["yt"] for x in mr], True))
    return w


def _fit(X, y, icpt=False):
    X, y = np.array(X, float), np.array(y, float)
    L = np.eye(X.shape[1]) * RIDGE
    if icpt:
        L[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + L, X.T @ y)


ADAPT = {"on": False, "spread": None, "total": None, "min_gap": {}, "max_gap": {}, "stake": {}}   # set each run by adapt.compute


def fair(w, g, r, inj, adj=True):
    """Our fair home margin and total. adj: apply the adaptive weight multipliers (live only; never in the walk-forward test)."""
    if r.get("mkt") and "spread_m" in w:
        ws, wt = w["spread_m"], w["total_m"]
        if adj and ADAPT["on"]:
            ws = ws * np.array(ADAPT["spread"]) if ADAPT.get("spread") else ws
            wt = wt * np.array(ADAPT["total"]) if ADAPT.get("total") else wt
        return dict(margin=float(np.dot(ws, xs_m(g, r, inj))), total=float(np.dot(wt, xt_m(g, r, inj))) - TBIAS["v"])
    return dict(margin=float(np.dot(w["spread"], xs(g, r, inj))), total=float(np.dot(w["total"], xt(g, r, inj))) - TBIAS["v"])


def parts(w, g, r, inj):
    """Each part's contribution to our number (raw weights, market-rating fit only): what adapt.py checks the line against."""
    if not (r.get("mkt") and "spread_m" in w):
        return None
    return dict(spread=[round(float(a * b), 3) for a, b in zip(w["spread_m"], xs_m(g, r, inj))],
                total=[round(float(a * b), 3) for a, b in zip(w["total_m"], xt_m(g, r, inj))])


def min_gap(mk):
    return ADAPT["min_gap"].get(mk, RULES[mk]["min_gap"])


def total_bias(games, pre, w, now):
    """Our average (fair total - opening total) over the last TBIAS_DAYS days: subtracted from every fair total."""
    lo, hi = (now - timedelta(days=TBIAS_DAYS)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d")
    d = []
    for g in games:
        r = pre.get(g["id"])
        if not r or not (lo <= g["start"][:10] < hi):
            continue
        o = cur_of(g["snaps"][0], "total") if g.get("snaps") else None
        o = o or ((g.get("espn_open") or {}).get("total"))
        if not o or o[0] is None:
            continue
        d.append(fair(w, g, r, [0, 0])["total"] - o[0])
    return round(float(np.mean(d)), 2) if len(d) >= 50 else 0.0


def _inj_pair(g, t_iso=None):
    i = news.inj_at(g, t_iso)
    return [i[0], i[1]]


def pick(mk, fr, cur):
    """Our side and gap (points) against a market line [line, price_a, price_b]."""
    if not cur or cur[0] is None:
        return None
    if mk == "spread":
        gap = fr["margin"] + cur[0]                  # home margin vs the points home is giving
        return ("home" if gap > 0 else "away"), abs(gap)
    gap = fr["total"] - cur[0]
    return ("over" if gap > 0 else "under"), abs(gap)


def eligible(mk, r):
    return bool(r) and r.get("d1") and r.get("n", 0) >= RULES[mk]["min_games"]


# ---------------- daily: fit + honest walk-forward test at the opening line ----------------
def _train_rows(games, pre):
    rows = []
    for g in games:
        r, res = pre.get(g["id"]), g.get("result") or {}
        if not r or res.get("hs") is None or not r.get("d1") or r.get("n", 0) < 1:
            continue
        inj = r.get("absent") or [0.0, 0.0]
        x = dict(d=g["start"][:10], g=g, r=r, xs=xs(g, r, inj), xt=xt(g, r, inj), ym=res["hs"] - res["as"], yt=res["hs"] + res["as"])
        if r.get("mkt"):
            x.update(xs_m=xs_m(g, r, inj), xt_m=xt_m(g, r, inj))
        rows.append(x)
    return sorted(rows, key=lambda x: x["d"])


def backtest(games, pre):
    """Weekly refits on only earlier games; each game judged at ESPN's DraftKings opening line against the close.
    Returns (weights fit on everything, picks)."""
    rows = _train_rows(games, pre)
    weeks = defaultdict(list)
    for x in rows:
        d = date.fromisoformat(x["d"])
        weeks[d - timedelta(days=d.weekday())].append(x)
    tr, picks = [], []
    for wk in sorted(weeks):
        if len(tr) >= MIN_TRAIN:
            w = _fit_all(tr)
            for x in weeks[wk]:
                g, r = x["g"], x["r"]
                o, c = g.get("espn_open") or {}, g.get("close") or {}
                fr = fair(w, g, r, [0.0, 0.0], adj=False)   # injuries aren't known at the open
                for mk in ("spread", "total"):
                    if not eligible(mk, r) or not o.get(mk) or not c.get(mk) or o[mk][0] is None or c[mk][0] is None:
                        continue
                    if mk == "spread" and (reversed_open(g) or untrusted(g, r, o[mk][0])):
                        continue                                # not a spread we'd bet, or never a real line (see reversed_lines)
                    side, gap = pick(mk, fr, o[mk])
                    clv = clv_of(mk, SP, side, o[mk], c[mk])
                    if clv is None:
                        continue
                    mv = c[mk][0] - o[mk][0]
                    tow = mv * (-1 if side in ("home", "under") else 1)     # + = the close moved our way
                    picks.append(dict(d=x["d"], mk=mk, gap=round(gap, 2), clv=round(clv, 4), tow=round(tow, 2), n=r.get("n", 0), mo=x["d"][5:7],
                                      bet=egap(mk, gap, o[mk][1] if side in ("home", "over") else o[mk][2]) >= RULES[mk]["min_gap"]))
        tr += weeks[wk]
    w = _fit_all(rows)
    sd = dict(spread=float(np.std([x["ym"] - np.dot(w["spread"], x["xs"]) for x in rows])),
              total=float(np.std([x["yt"] - np.dot(w["total"], x["xt"]) for x in rows])))
    return w, sd, picks


def _conf(clvs):
    if len(clvs) < 2:
        return None
    m, s = float(np.mean(clvs)), max(float(np.std(clvs)), 0.02)
    return ncdf(m / (s / math.sqrt(len(clvs))))


def summarize(picks, mk):
    """Model card from the walk-forward test: CLV, confidence, daily pace, confidence history, gap table, CLV-by-gap fit."""
    ps = [p for p in picks if p["mk"] == mk]
    bets = [p for p in ps if p["bet"]]
    clvs = [p["clv"] for p in bets]
    daily = defaultdict(int)
    for p in bets:
        daily[p["d"]] += 1
    # confidence history: every bet so far, as of each game day (ends at today's number)
    hist, run_ = [], []
    by_d = defaultdict(list)
    for p in bets:
        by_d[p["d"]].append(p["clv"])
    for d in sorted(by_d):
        run_ += by_d[d]
        pc = _conf(run_)
        if pc is not None and len(run_) >= 30:
            hist.append(dict(date=d, p=round(pc, 4), clv=round(float(np.mean(run_)), 4), n=len(run_)))
    # agreement by how far our number was from the open
    gaps = []
    edges = [0, 2, 3, 4, 5, 6, 8, 99]
    for a, b in zip(edges, edges[1:]):
        s = [p for p in ps if a <= p["gap"] < b]
        if len(s) < 20:
            continue
        gaps.append(dict(lo=a, hi=b if b < 99 else None, games=len(s), toward=round(float(np.mean([p["tow"] > 0 for p in s])), 3),
                         away=round(float(np.mean([p["tow"] < 0 for p in s])), 3),
                         conv=round(float(np.mean([p["tow"] for p in s]) / max(np.mean([p["gap"] for p in s]), 0.1)), 3),
                         clv=round(float(np.mean([p["clv"] for p in s])), 4), bet=a >= RULES[mk]["min_gap"]))
    # expected CLV given the gap (for the min-odds bar): least squares on every pick
    if len(ps) > 50:
        A = np.array([[1.0, min(p["gap"], 12)] for p in ps])
        fit = np.linalg.lstsq(A, np.array([p["clv"] for p in ps]), rcond=None)[0]
    else:
        fit = np.array([-0.023, 0.0])
    tow_b = [p["tow"] for p in bets]
    return dict(clv=round(float(np.mean(clvs)), 4) if clvs else None, clv_n=len(clvs), p=round(_conf(clvs), 4) if _conf(clvs) is not None else None,
                se=round(float(np.std(clvs) / math.sqrt(len(clvs))), 4) if len(clvs) > 1 else None,
                toward=round(float(np.mean([t > 0 for t in tow_b])), 3) if tow_b else None,
                daily=[dict(d=d, n=n) for d, n in sorted(daily.items())], hist=hist, gaps=gaps,
                edge_fit=[round(float(fit[0]), 5), round(float(fit[1]), 5)],
                seasons={str(y): dict(n=len(s), clv=round(float(np.mean(s)), 4)) for y in ("2024", "2025", "2026")
                         for s in [[p["clv"] for p in bets if SR.season_of(date.fromisoformat(p["d"])) == int(y)]] if s})


def exp_clv(md, gap):
    """Expected CLV for a bet this far from the market: the walk-forward test's average for that gap band
    (the straight-line fit if the band is too thin)."""
    for x in (md or {}).get("gaps") or []:
        if x["lo"] <= gap < (x["hi"] if x["hi"] is not None else 99) and x["games"] >= 30:
            return x["clv"]
    a, b = (md or {}).get("edge_fit") or [-0.023, 0.0]
    return a + b * min(gap, 12)


MIN_CLV = 0.0       # min odds = the worst price that still keeps expected CLV at break-even or better


def set_edges(bets, models):
    for b in bets.values():
        if b.get("sport") == SP and b.get("gap") is not None and b.get("result") == "pending":
            b["edge"] = cushion(b["mkt"], b["gap"])   # min odds from today's gap only
            b["min_clv"] = MIN_CLV


# ---------------- lock-time learning from the 15-minute readings ----------------
# Lock times are measured from the ESTIMATED open: the time by which most of a slate's lines are usually up
# (75% of the openings Cukey has watched), never the instant a line appears. Everything is anchored to that
# (or back from tip), and no lock time is ever earlier than 15 minutes after it.
OPEN_EST = {}                # market -> minutes from midnight (ET) of game day; negative = the night before


def _midnight(g):
    tip = parse_t(g["start"])
    return tip.replace(hour=0, minute=0, second=0, microsecond=0)


def _watched_opens(games, mk, now):
    """Minutes from game-day midnight when each line we watched go up appeared (last 60 days)."""
    out = []
    lo = (now - timedelta(days=60)).isoformat()
    for g in games:
        fs = g.get("first_seen")
        if not fs or g["start"] < lo:
            continue
        for x in g.get("snaps") or []:
            if cur_of(x, mk):
                if fs < x[0]:                        # we saw the game with no line, then the line appeared
                    out.append((parse_t(x[0]) - _midnight(g)).total_seconds() / 60)
                break
    return sorted(out)


def estimate_open(games, mk, now):
    v = _watched_opens(games, mk, now)
    if len(v) < OPEN_MIN_SEEN:
        return dict(off=OPEN_DEFAULT, n=len(v), source="typical")
    p75 = v[min(len(v) - 1, int(0.75 * len(v)))]
    off = int(math.ceil(p75 / 15.0) * 15)
    return dict(off=off, n=len(v), source="learned", p50=round(v[len(v) // 2]), share=round(sum(1 for x in v if x <= off) / len(v), 3))


def clock_of(off):
    """Minutes from game-day midnight -> '9:15 PM night before' / '11:00 AM day of'."""
    d, m = divmod(int(off), 1440)
    h, mm = divmod(m, 60)
    t = f"{h % 12 or 12}:{mm:02d} {'AM' if h < 12 else 'PM'}"
    return t + (" night before" if d == -1 else " day of" if d == 0 else f", {-d} days before")


def est_open(g, mk):
    return _midnight(g) + timedelta(minutes=OPEN_EST.get(mk, OPEN_DEFAULT))


def slot_time(g, mk, slot):
    """When this game's lock time falls: never before 15 minutes after the estimated open, never after 15 before tip."""
    tip = parse_t(g["start"])
    e = est_open(g, mk)
    m = int(slot[1:])
    t = e + timedelta(minutes=m) if slot[0] == "o" else tip - timedelta(minutes=m)
    t = max(t, e + timedelta(minutes=15))
    return min(t, tip - timedelta(minutes=15))


def _line_at(g, mk, t_iso):
    """The line on the board at a time. If it wasn't up yet (we were watching), the first line after it - that's
    when the bet would really lock. None if we weren't watching yet."""
    best, first = None, None
    for x in g.get("snaps") or []:
        c = cur_of(x, mk)
        if not c:
            continue
        if x[0] <= t_iso:
            best = (c, x[0])
        elif first is None:
            first = (c, x[0])
    if best:
        return best
    if first and g.get("first_seen") and g["first_seen"] <= t_iso:
        return first
    return None


def replay(g, mk, w, r):
    """Every lock time for one finished game: {slot: [clv, gap, moved our way]} where the rule would have bet."""
    cl = norm(mk, (g.get("close") or {}).get(mk))
    if not cl or (mk == "spread" and (reversed_open(g) or untrusted(g, r, ((g.get("espn_open") or {}).get("spread") or [None])[0]))):
        return {}
    out = {}
    for sl in SLOTS:
        ti = slot_time(g, mk, sl).isoformat(timespec="minutes")
        got = _line_at(g, mk, ti)
        if not got:
            continue
        cur, at = got
        fr = fair(w, g, r, _inj_pair(g, at))
        side, gap = pick(mk, fr, cur)
        if gap < RULES[mk]["min_gap"]:
            continue
        c = clv_of(mk, SP, side, cur, cl)
        if c is not None:
            tow = (cl[0] - cur[0]) * (-1 if side in ("home", "under") else 1)     # + = the close moved our way
            out[sl] = [round(c, 4), round(gap, 1), round(tow, 1)]
    return out


def update_timing(timing, games, pre, w):
    """timing = {"est": {...}, "games": {gid: {...}}}. Replays are redone if the estimated open moves."""
    n = 0
    est = dict({mk: OPEN_EST.get(mk, OPEN_DEFAULT) for mk in ("spread", "total")}, v=2)    # v2: reversed lines removed
    if timing.get("est") != est:
        timing.clear()
        timing.update(est=est, games={})
    tg = timing["games"]
    for g in games:
        if g["id"] in tg or not g.get("close") or not g.get("snaps") or (g.get("result") or {}).get("hs") is None:
            continue
        r = pre.get(g["id"])
        tg[g["id"]] = dict(d=g["start"][:10], **{mk: replay(g, mk, w, r) for mk in ("spread", "total") if eligible(mk, r)})
        n += 1
    return n


def slot_label(sl, mk=None):
    m = int(sl[1:])
    hm = f"{m // 60}:{m % 60:02d}"
    if sl[0] == "o":
        return f"Open + {hm}" + (f" · {clock_of(OPEN_EST.get(mk, OPEN_DEFAULT) + m).split(' night')[0].split(' day')[0].split(',')[0]}" if mk else "")
    return f"{hm} before tip"


def lock_text(sl, mk):
    if sl[0] == "o":
        return clock_of(OPEN_EST.get(mk, OPEN_DEFAULT) + int(sl[1:]))
    return slot_label(sl)


def rate_slots(timing, mk):
    acc = defaultdict(list)
    days = defaultdict(set)
    tg = timing.get("games") or {}
    for gid, t in tg.items():
        for sl, v in (t.get(mk) or {}).items():
            acc[sl].append(v[0])
            days[sl].add(t["d"])
    rows = []
    for sl in SLOTS:
        v = acc.get(sl) or []
        n = len(v)
        m = float(np.mean(v)) if v else None
        se = max(float(np.std(v)), 0.02) / math.sqrt(n) if n > 1 else None
        rows.append(dict(k=sl, label=slot_label(sl, mk), n=n, days=len(days.get(sl, ())), clv=round(m, 4) if m is not None else None,
                         score=round(m - se, 4) if n >= SLOT_MIN_N and se is not None else None))
    rated = [x for x in rows if x["score"] is not None]
    best = max(rated, key=lambda x: x["score"]) if rated else None
    dflt = next(x for x in rows if x["k"] == DEFAULT_SLOT)
    trusted = bool(best and best["n"] >= TRUST_N and best["days"] >= TRUST_DAYS and best["k"] != DEFAULT_SLOT
                   and (dflt["clv"] is None or best["score"] > dflt["clv"]))
    lock = best["k"] if trusted else DEFAULT_SLOT
    return dict(slots=rows, best=best["k"] if best else None, default=DEFAULT_SLOT, lock=lock, trusted=trusted,
                lock_label=lock_text(lock, mk), lock_slot=slot_label(lock), games=sum(1 for t in tg.values() if mk in t))


# ---------------- bets ----------------
def _key(g, mk):
    return f"{SP}|{g['id']}|{mk}"


def _floor15(t):
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


def cushion(mk, gap):
    """Min odds for an NCAAB bet: the points we have beyond the minimum gap, turned into win-% (a point is worth about
    0.4/SD near a coin flip). The worst price you can take = the locked price's break-even + this cushion."""
    sd = C.SPORTS[SP]["sd"] if mk == "spread" else C.SPORTS[SP]["sd_tot"]
    return round(max(0.0, gap - min_gap(mk)) * 0.3989 / sd, 4)


# "too good to be true": a gap this big usually means news we can't see (a scratch, a suspension): skip it
MAX_GAP = {"spread": 12.0, "total": 15.0}


def lock_due(games, pre, w, models, timing_rate, bets, decided, now):
    """Every 15-minute scan outside midnight-8am ET: a game locks the moment our number is far enough from
    DraftKings' (min_gap) and both teams have played enough, ONLY while the line is still its opener (same number,
    our side's price within OPEN_PRICE_TOL of where it opened). A line that has moved never locks: the edge was
    tested at the open, and a line that moved away from our number has sharp money against it. Guards: a line that just jumped with no injury news
    we can see waits a run; a gap past MAX_GAP is skipped (likely news). One bet per side of a line, ever; the other
    side can still lock later if the line crosses over and clears the bar on its own."""
    from .bets import quiet, steam, taken, bet_key, off_opener
    made, stamp = [], now.isoformat(timespec="minutes")
    if quiet(now):
        return made
    for g in games:
        if g.get("state") != "pre" or not g.get("snaps"):
            continue
        tip = parse_t(g["start"])
        if tip <= now:
            continue
        r = pre.get(g["id"])
        for mk in ("spread", "total"):
            if not eligible(mk, r):
                continue
            cur = cur_of(g["snaps"][-1], mk)
            if not cur:
                continue
            fr = fair(w, g, r, _inj_pair(g))
            side, gap = pick(mk, fr, cur)
            price = cur[1] if side in ("home", "over") else cur[2]
            eg = egap(mk, gap, price)                   # the gap with the price in it: decides the bet and its size
            if eg < min_gap(mk) or taken(bets, SP, g["id"], mk, side):
                continue
            if mk == "spread" and abs(cur[0]) >= MAX_SPREAD_LINE:
                continue
            k = bet_key(SP, g["id"], mk, side)
            bad = untrusted(g, r, cur[0]) if mk == "spread" else None
            if bad:
                decided[k] = dict(at=stamp, why=f"{gap:.1f} pts from our number, but {bad}")
                continue
            cap = ADAPT["max_gap"].get(mk, MAX_GAP[mk])
            if gap > cap:
                decided[k] = dict(at=stamp, why=f"{gap:.1f} pts from our number: past the {cap:g}-pt cap" +
                                  (" (likely news)" if cap == MAX_GAP[mk] else " (that gap band's lines move away from us)"))
                continue
            why = off_opener(g, mk, side, cur)
            if why:
                decided[k] = dict(at=stamp, why=f"{gap:.1f} pts from our number, but the {why}")
                continue
            if steam(g, SP, mk, now):
                continue                            # line just jumped with no injury news: look again next run
            if am_prob(price) is None:
                continue
            ex = cushion(mk, gap)
            bets[k] = dict(key=k, sport=SP, gid=g["id"], mkt=mk, slot=_floor15(now).isoformat(timespec="minutes"), locked_at=stamp, lock_rule="edge",
                           side=side, line=cur[0], price=price, cur=cur, gap=round(gap, 1), egap=round(eg, 2),
                           fair=round(-fr["margin"], 1) if mk == "spread" else round(fr["total"], 1),
                           edge=round(ex, 4), min_clv=MIN_CLV, start=g["start"], date=tip.strftime("%Y-%m-%d"),
                           game=f"{g['away']['abbr']} @ {g['home']['abbr']}", away=g["away"]["abbr"], home=g["home"]["abbr"],
                           away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"), tv=g.get("tv"),
                           units=units_of(mk, eg) * UNIT, track=(SP, mk) not in LIVE,
                           clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
            if (SP, mk) in LIVE:
                made.append(bets[k])                    # alerts only for the live market
    return made


def replay_locks(games, pre, w, models, trate, bets, decided, start, now):
    """Re-run every 15-minute scan from `start` to now with today's rules, using only the lines each scan would
    have seen (snapshots up to that time). Bets it makes are stamped at that scan, at that scan's line."""
    t = _floor15(start) + timedelta(minutes=15)
    while t < now:
        ts = t.isoformat(timespec="minutes")
        view = []
        for g in games:
            sn = [x for x in (g.get("snaps") or []) if x[0] <= ts]
            if sn and parse_t(g["start"]) > t:
                view.append(dict(g, snaps=sn, state="pre"))
        for b in lock_due(view, pre, w, models, trate, bets, decided, t):
            b["replayed"] = True
        t += timedelta(minutes=15)


def grade(bets, by_id, now):
    for b in bets.values():
        g = by_id.get(b["gid"])
        if not g:
            continue
        if g.get("tv") and not b.get("tv"):
            b["tv"] = g["tv"]
        if b["mkt"] == "spread" and reversed_open(g):           # the teams were swapped in the feed: nobody could bet this number
            if b["result"] != "void":
                b.update(result="void", profit=0.0, clv=None, live_clv=None, close_final=True, reversed=True, graded_at=now.isoformat(timespec="minutes"))
            continue
        if b.pop("reversed", None):                            # voided by an earlier, stricter check: grade it normally
            b.update(result="pending", profit=None, clv=None, live_clv=None, close_final=False, graded_at=None)
        cl = norm(b["mkt"], (g.get("close") or {}).get(b["mkt"]))
        if cl and not b["close_final"]:
            c = clv_of(b["mkt"], SP, b["side"], b["cur"], cl)
            b.update(clv=round(c, 4) if c is not None else None, close=cl[0], close_final=True)
        elif not b["close_final"] and g.get("snaps"):
            cur = cur_of(g["snaps"][-1], b["mkt"])
            if cur:
                c = clv_of(b["mkt"], SP, b["side"], b["cur"], cur)
                b["live_clv"] = round(c, 4) if c is not None else None
        r = g.get("result") or {}
        if b["result"] == "pending" and r.get("hs") is not None:
            hs, as_ = r["hs"], r["as"]
            v = (hs - as_) + b["line"] if b["mkt"] == "spread" else (hs + as_) - b["line"]
            win = (v > 0) if b["side"] in ("home", "over") else (v < 0)
            res = "push" if v == 0 else "win" if win else "loss"
            b.update(result=res, profit=round(b["units"] * (am_dec(b["price"]) - 1), 4) if res == "win" else (-b["units"] if res == "loss" else 0.0),
                     final=f"{g['away']['abbr']} {as_:g} - {g['home']['abbr']} {hs:g}", graded_at=now.isoformat(timespec="minutes"))
        elif b["result"] == "pending" and r.get("postponed"):
            b.update(result="void", profit=0.0, graded_at=now.isoformat(timespec="minutes"))


def intraday(bets, now):
    day = now.strftime("%Y-%m-%d")
    path = os.path.join(P_INTRA, f"{day}.json")
    hist = load(path, [])
    today = [b for b in bets.values() if b["date"] == day and b["result"] != "void"]
    vals = [((b["clv"] if b["close_final"] else b["live_clv"]), b) for b in today]
    vals = [(c, b) for c, b in vals if c is not None]
    if vals:
        pt = dict(t=now.isoformat(timespec="minutes"), avg=round(sum(c for c, _ in vals) / len(vals), 4), n=len(vals),
                  final=sum(1 for _, b in vals if b["close_final"]), xp=round(sum(clv_ev(c, b["price"]) * b["units"] for c, b in vals), 3))
        if not hist or hist[-1]["t"] != pt["t"]:
            hist.append(pt)
            save(path, hist)
    return {"date": day, "points": hist}


def planned(games, pre, timing_rate, bets, decided, now):
    out = {}
    for g in games:
        if g.get("state") != "pre" or parse_t(g["start"]) <= now:
            continue
        r = pre.get(g["id"])
        for mk in ("spread", "total"):
            if _key(g, mk) in bets or _key(g, mk) in decided or not eligible(mk, r):
                continue
            t = slot_time(g, mk, timing_rate[mk]["lock"])
            t = max(_floor15(t), _floor15(now) + timedelta(minutes=15)) if _floor15(t) <= now else _floor15(t)
            k = t.isoformat(timespec="minutes")
            e = out.setdefault(k, dict(slot=k, sports={}, live_sports=[SP], games=0, live=True, mkts={}))
            e["sports"][SP] = e["sports"].get(SP, 0) + 1
            e["games"] += 1
            e["mkts"][f"{SP}|{mk}"] = e["mkts"].get(f"{SP}|{mk}", 0) + 1
    return sorted(out.values(), key=lambda e: e["slot"])


def waiting(games, pre, trate, bets, decided, now):
    """Qualifying games whose lock time has come but DraftKings hasn't posted the line yet: they lock the moment it's up."""
    n = 0
    for g in games:
        st = parse_t(g["start"])
        if g.get("state") != "pre" or st <= now:
            continue
        for mk in ("spread", "total"):
            if _key(g, mk) in bets or _key(g, mk) in decided or not eligible(mk, pre.get(g["id"])):
                continue
            if now >= _floor15(slot_time(g, mk, trate[mk]["lock"])) and not cur_of((g.get("snaps") or [[None] * 9])[-1], mk):
                n += 1
    return dict(n=n, how="the moment its line goes up")


# ---------------- one-time: what Bet Slip would have bet before it went live (opening lines) ----------------
BACKFILL_FROM = "2026-12-01"


def backfill(games, pre, bets, decided, first_day, last_day, mkts=("spread", "total"), redo=False):
    """Games from first_day through last_day, judged at DraftKings' opening line, with that morning's ratings and a
    fair-line model fit only on games before first_day (no hindsight). Injuries count as unknown, as at the open."""
    rows = [x for x in _train_rows(games, pre) if x["d"] < first_day]
    w = _fit_all(rows)
    keep = TBIAS["v"]                       # totals re-centered as they would have been on first_day: this fit's average
    lo = (date.fromisoformat(first_day) - timedelta(days=TBIAS_DAYS)).isoformat()      # gap to the opener over the
    d0 = []                                                                          # 30 days before
    for g in games:
        r, o = pre.get(g["id"]), (g.get("espn_open") or {}).get("total")
        if r and o and o[0] is not None and lo <= g["start"][:10] < first_day:
            TBIAS["v"] = 0.0
            d0.append(fair(w, g, r, [0.0, 0.0], adj=False)["total"] - o[0])
    TBIAS["v"] = round(float(np.mean(d0)), 2) if len(d0) >= 50 else 0.0
    made = 0
    for g in games:
        d = parse_t(g["start"]).strftime("%Y-%m-%d")
        if not (first_day <= d <= last_day):
            continue
        r, o = pre.get(g["id"]), g.get("espn_open") or {}
        if not r:
            continue
        fr = fair(w, g, r, [0.0, 0.0], adj=False)
        for mk in mkts:
            k = _key(g, mk)
            if k in bets or (k in decided and not redo) or not eligible(mk, r):
                continue
            cur = o.get(mk) or (cur_of(g["snaps"][0], mk) if g.get("snaps") else None)
            if not cur or cur[0] is None:
                continue
            side, gap = pick(mk, fr, cur)
            eg = egap(mk, gap, cur[1] if side in ("home", "over") else cur[2])
            if eg < RULES[mk]["min_gap"] or gap > MAX_GAP[mk] or (mk == "spread" and abs(cur[0]) >= MAX_SPREAD_LINE):
                continue
            price = cur[1] if side in ("home", "over") else cur[2]
            if am_prob(price) is None:
                continue
            t = _floor15(slot_time(g, mk, DEFAULT_SLOT))
            tip = parse_t(g["start"])
            bets[k] = dict(key=k, sport=SP, gid=g["id"], mkt=mk, slot=t.isoformat(timespec="minutes"), locked_at=t.isoformat(timespec="minutes"),
                           lock_rule="open (rebuilt)", rebuilt=True, side=side, line=cur[0], price=price, cur=list(cur), gap=round(gap, 1), egap=round(eg, 2),
                           fair=round(-fr["margin"], 1) if mk == "spread" else round(fr["total"], 1), edge=None,
                           start=g["start"], date=tip.strftime("%Y-%m-%d"), game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                           away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"),
                           tv=g.get("tv"), units=units_of(mk, eg) * UNIT, track=(SP, mk) not in LIVE,
                           clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
            made += 1
    TBIAS["v"] = keep
    return made


# ---------------- models pulled in from Cukey (bets, lock times and stats exactly as Cukey runs them) ----------------
FROM_CUKEY = []   # none: Bet Slip is NCAAB only (Challenger and WTA 125 removed Dec 8, NHL totals Dec 30)


def extra_bets(cukey):
    return {k: b for k, b in ((cukey or {}).get("bets") or {}).items() if (b["sport"], b["mkt"]) in FROM_CUKEY}


def from_cukey(cukey, now):
    """-> (models {sport: {mkt: model}}, history rows, lock windows, Cukey's line-open times, ratings tables {sport: rows})"""
    if not cukey:
        return {}, [], [], {}, {}
    from . import opens as OP
    from .bets import lock_cp, lock_time, open_state, ready
    models, hist, plan, opens = {}, [], {}, {}
    for sp, mk in FROM_CUKEY:
        md = ((cukey.get("models") or {}).get(sp) or {}).get(mk)
        if not isinstance(md, dict) or "status" not in md:
            continue
        oi = (cukey.get("oinfo") or {}).get(sp) or OP.DEFAULT[sp]
        opens[sp] = dict(oi, text=OP.describe(oi))
        cp = lock_cp(md)
        live = ready(md) and sp not in C.HOLD_SPORTS
        when = OP.describe(oi) if cp == "open" else (f"{cp[1:]}h after open" if isinstance(cp, str) else f"{cp}h before tip")
        models.setdefault(sp, {})[mk] = dict({k: v for k, v in md.items() if k not in ("weights", "cap")}, src="cukey", live_cukey=live, lock_label=when)
        hist += [h for h in cukey.get("history") or [] if h.get("sport") == sp and h.get("mkt") == mk and h.get("p") is not None]
        if not live:
            continue
        for g in (cukey.get("games") or {}).get(sp) or []:
            if g.get("state") != "pre" or parse_t(g["start"]) <= now:
                continue
            st = lock_time(g, cp, oi)
            if cp == "open" and open_state(g, st, now) == "missed":
                continue
            if st <= now - timedelta(minutes=15):
                continue
            k = st.isoformat(timespec="minutes")
            e = plan.setdefault(k, dict(slot=k, sports={}, live_sports=[sp], games=0, live=True, mkts={}))
            e["sports"][sp] = e["sports"].get(sp, 0) + 1
            e["games"] += 1
            e["mkts"][f"{sp}|{mk}"] = e["mkts"].get(f"{sp}|{mk}", 0) + 1
    tables = cukey.get("tables") or {}
    tabs = {sp: (tables.get(sp) or [])[:(100 if sp == "nhl" else 300)] for sp, _ in FROM_CUKEY if tables.get(sp)}
    return models, hist, sorted(plan.values(), key=lambda e: e["slot"]), opens, tabs


# ---------------- run ----------------
def run(store, now, games=None, cukey=None):
    games = games if games is not None else store.all(SP)
    state = load(P_STATE, {})
    if not state.get("live_from"):
        state["live_from"] = now.isoformat(timespec="minutes")     # bets and results start here
    pre, table, meta = SR.build(games)
    today = now.strftime("%Y-%m-%d")
    mdl = load(P_MODEL, {})
    refit = mdl.get("date") != today or not mdl.get("w") or mdl.get("v") != MODEL_V
    recent = (now - timedelta(days=3)).strftime("%Y-%m-%d")     # market ratings: every day for the refit, else just what's needed now
    SM.attach(games, pre, None if refit else {g["start"][:10] for g in games if g["start"][:10] >= recent})
    if refit:
        w, sd, picks = backtest(games, pre)
        models = {mk: summarize(picks, mk) for mk in ("spread", "total")}
        mdl = dict(date=today, v=MODEL_V, w={k: [round(float(x), 5) for x in v] for k, v in w.items()}, sd=sd, models=models, meta=meta)
        save(P_MODEL, mdl)
    w = {k: np.array(v) for k, v in mdl["w"].items()}
    if refit or "tbias" not in mdl:
        TBIAS["v"] = 0.0
        mdl["tbias"] = total_bias(games, pre, w, now)
        save(P_MODEL, mdl)
    TBIAS["v"] = mdl["tbias"]
    models = mdl["models"]
    opens = {mk: estimate_open(games, mk, now) for mk in ("spread", "total")}
    OPEN_EST.update({mk: o["off"] for mk, o in opens.items()})
    state["opens"] = opens
    timing = load(P_TIME, {})
    if update_timing(timing, games, pre, w):
        save(P_TIME, timing)
    trate = {mk: rate_slots(timing, mk) for mk in ("spread", "total")}
    bets, decided = load(P_BETS, {}), load(P_DEC, {})
    if not state.get("reset_v2"):              # one time: fresh start. Results, Today's CLV and model confidence count
        bets.clear()                            # only bets locked from here on (lock-on-edge going live)
        decided.clear()
        state["live_from"] = now.isoformat(timespec="minutes")
        if os.path.isdir(P_INTRA):
            for f in os.listdir(P_INTRA):
                os.remove(os.path.join(P_INTRA, f))
        state["reset_v2"] = state["live_from"]
        state.setdefault("backfill_v1", "skipped: fresh start")
    if not state.get("mkt_v1"):               # one time: market ratings go live. NCAAB bets locked by the old model are
        gone = [k for k, b in bets.items() if b.get("sport") == SP]     # removed; the new model re-locks whatever clears the bar
        for k in gone:
            bets.pop(k)
        for k in [k for k in decided if k.startswith(SP + "|")]:
            decided.pop(k)
        p = os.path.join(P_INTRA, f"{today}.json")                    # today's CLV line restarts without them
        if os.path.exists(p):
            os.remove(p)
        state["mkt_v1"] = dict(at=now.isoformat(timespec="minutes"), removed=gone)
    if not state.get("backfill_v1"):          # one time: Dec 1 up to the day Bet Slip went live, at opening lines
        last = (parse_t(state["live_from"]) - timedelta(days=1)).strftime("%Y-%m-%d")
        state["backfill_v1"] = dict(at=now.isoformat(timespec="minutes"), n=backfill(games, pre, bets, decided, BACKFILL_FROM, last), to=last)
    if not state.get("rules_v2"):             # one time: the 20-pt spread cap and re-centered totals, applied back to the
        gone = [k for k, b in bets.items() if b.get("sport") == SP]     # fresh start: NCAAB bets are rebuilt scan by scan
        for k in gone:                                                  # as the new rules would have locked them (graded
            bets.pop(k)                                                 # below like any other bet)
        for k in [k for k in decided if k.startswith(SP + "|")]:
            decided.pop(k)
        replay_locks(games, pre, w, models, trate, bets, decided, parse_t(state["live_from"]), now)
        p = os.path.join(P_INTRA, f"{today}.json")
        if os.path.exists(p):
            os.remove(p)
        state["rules_v2"] = dict(at=now.isoformat(timespec="minutes"), removed=gone,
                                 rebuilt=[k for k, b in bets.items() if b.get("sport") == SP])
    if not state.get("openers_v1"):           # one time: openers only, applied back to every NCAAB bet already locked.
        from .bets import off_opener            # bets locked after their line moved off the opener are removed
        gid = {g["id"]: g for g in games}
        gone = [k for k, b in bets.items() if b.get("sport") == SP and gid.get(b["gid"])
                and off_opener(gid[b["gid"]], b["mkt"], b["side"], b.get("cur") or [b["line"], b["price"], b["price"]])]
        for k in gone:
            bets.pop(k)
        p = os.path.join(P_INTRA, f"{today}.json")                    # today's CLV line restarts without them
        if os.path.exists(p):
            os.remove(p)
        state["openers_v1"] = dict(at=now.isoformat(timespec="minutes"), removed=gone)
    if not state.get("focus_v1"):             # one time: NCAAB spreads only. Totals bets already locked move to tracking
        moved = [k for k, b in bets.items() if (b.get("sport"), b.get("mkt")) not in LIVE]   # (off Plays and Results)
        for k in moved:
            bets[k]["track"] = True
        p = os.path.join(P_INTRA, f"{today}.json")                    # today's CLV line restarts with spreads only
        if os.path.exists(p):
            os.remove(p)
        state["focus_v1"] = dict(at=now.isoformat(timespec="minutes"), moved=moved)
    if not state.get("totals_v2"):            # one time (Dec 12): totals model rebuilt (recent form, 4-pt gap). Its tracking
        old = {k: b for k, b in bets.items() if b.get("sport") == SP and b.get("mkt") == "total"}   # record starts fresh;
        if old:                                                                                       # the old model's bets
            save(os.path.join(DIR, "archive_totals_v1.json"), old)                                    # are kept in an archive
            for k in old:
                bets.pop(k)
        state["totals_v2"] = dict(at=now.isoformat(timespec="minutes"), archived=len(old))
    if not state.get("totals_bf_v1"):         # one time: the rebuilt totals model's bets from Dec 8 through today, at the
        SM.attach(games, pre, None)           # (market ratings for every day, as the walk-forward test has them)
        state["totals_bf_v1"] = dict(at=now.isoformat(timespec="minutes"),   # opening line, fit only on games before Dec 8
                                     n=backfill(games, pre, bets, decided, "2026-12-08", today, mkts=("total",), redo=True))
    promoted = []
    if not state.get("totals_live_v1"):       # one time (Dec 12): NCAAB totals go live. Its rebuilt record since Dec 8 moves
        for b in bets.values():               # onto Plays / Bet Log / Results; today's open bets alert now
            if b.get("sport") == SP and b.get("mkt") == "total" and b.get("track"):
                b["track"] = False
                if b.get("result") == "pending" and parse_t(b["start"]) > now:
                    promoted.append(b)
        p = os.path.join(P_INTRA, f"{today}.json")                    # Today's CLV restarts with totals in it
        if os.path.exists(p):
            os.remove(p)
        state["totals_live_v1"] = dict(at=now.isoformat(timespec="minutes"), alerted=len(promoted))
    if not state.get("scale10_v1"):           # one time (Dec 28): 1u-10u scale, past bets included (see resize)
        f = resize({k: b for k, b in bets.items() if b.get("sport") == SP})
        for b in bets.values():
            if b.get("kpct"):
                b["kpct"] = round(b["kpct"] / f, 5)              # same dollars per day as before, spread over more units
        state["kelly_hist"] = {d: round(v / f, 5) for d, v in (state.get("kelly_hist") or {}).items()}
        p = os.path.join(P_INTRA, f"{today}.json")                 # today's expected profit restarts at the new sizes
        if os.path.exists(p):
            os.remove(p)
        state["sized_v"] = [list(x) for x in SPREAD_UNITS]
        state["scale10_v1"] = dict(at=now.isoformat(timespec="minutes"), factor=round(f, 3))
    if state.get("sized_v") != [list(x) for x in SPREAD_UNITS]:   # sizing schedule set or changed: re-size every live spread bet to it, past ones
        for b in bets.values():                 # too (graded profit rescaled to the new units)
            if (b.get("sport"), b.get("mkt")) in LIVE and b.get("mkt") == "spread" and b.get("gap") is not None:
                u = spread_units(b["gap"]) * UNIT
                if b.get("profit") is not None and b.get("units"):
                    b["profit"] = round(b["profit"] * u / b["units"], 4)
                b["units"] = u
        p = os.path.join(P_INTRA, f"{today}.json")                    # today's expected profit restarts at the new sizes
        if os.path.exists(p):
            os.remove(p)
        state["sized_v"] = [list(x) for x in SPREAD_UNITS]
    for b in bets.values():
        b.setdefault("track", (b.get("sport"), b.get("mkt")) not in LIVE)
    agree = AG.start(now)                     # market agreement on every game, bet or not
    names = {"spread": [(k, n) for k, n, _ in S_FEAT_M], "total": [(k, n) for k, n, _ in T_FEAT_M]}
    adp = AD.compute(agree, models, RULES, MAX_GAP, names, now)
    ADAPT.update(on=True, min_gap={mk: adp[mk]["min_gap"] for mk in ("spread", "total")},
                 max_gap={mk: adp[mk]["max_gap"] for mk in ("spread", "total")},
                 stake={mk: adp[mk]["stake"] for mk in ("spread", "total")},
                 spread=adp["spread"]["cur"]["mults"] if adp["spread"]["features"]["active"] else None,
                 total=adp["total"]["cur"]["mults"] if adp["total"]["features"]["active"] else None)
    state["adapt"] = adp
    new = lock_due(games, pre, w, models, trate, bets, decided, now) + promoted
    kp = kelly(mdl["models"], {k: b for k, b in bets.items() if b.get("sport") == SP})["unit_pct"]   # today's Kelly 1u: stamped
    state.setdefault("kelly_hist", {})[today] = kp                                                    # on each new bet and kept
    for b in new:                                                                                     # by day for the page
        b.setdefault("kpct", kp)
    set_edges(bets, models)
    by_id = {g["id"]: g for g in games}
    for b in bets.values():                      # each open bet's CLV as of the run before: the arrow next to CLV on the Plays tab
        b.pop("prev_clv", None)
        if not b["close_final"] and b.get("live_clv") is not None:
            b["prev_clv"] = b["live_clv"]
    grade(bets, by_id, now)
    xb = {k: dict(b, track=(b["sport"], b["mkt"]) not in LIVE) for k, b in extra_bets(cukey).items()
          if (b.get("locked_at") or "") >= state["live_from"]}   # Cukey bets from the reset on (NHL totals: tracked)
    for k in [k for k, c in agree["calls"].items() if (c["sport"], c["mkt"]) not in LIVE_GROUPS]:
        agree["calls"].pop(k)                 # markets no longer on Bet Slip (Challenger, WTA 125)
    track_ncaab(agree, games, pre, w)
    cg = (cukey or {}).get("games") or {}
    for sp_, mk_ in FROM_CUKEY:
        AG.track_cukey(agree, sp_, mk_, cg.get(sp_) or [], ((cukey or {}).get("models") or {}).get(sp_, {}).get(mk_),
                       ((cukey or {}).get("ratings") or {}).get(sp_), ((cukey or {}).get("fairs") or {}).get(sp_))
    AG.grade(agree, {**{(SP, g["id"]): g for g in games}, **{(sp_, g["id"]): g for sp_, gs_ in cg.items() for g in gs_ or []}})
    AG.prune(agree, now)
    save(AG.P, agree)
    ct = intraday({k: b for k, b in {**bets, **xb}.items() if not b.get("track")}, now)     # Today's CLV: live bets only
    save(P_BETS, bets)
    save(P_DEC, decided)
    save(P_STATE, state)
    export(now, games, pre, table, meta, mdl, trate, bets, decided, ct, state, cukey, xb, agree)
    return new


def _agree(mk, md, timing, tr):
    """Market agreement rows: the walk-forward test at the open, then the live lock times we've measured."""
    g0 = [x for x in md.get("gaps") or [] if x["bet"]]
    n0 = sum(x["games"] for x in g0) or 1
    rows = {"open": dict(games=md.get("clv_n") or 0, toward=md.get("toward"), clv=md.get("clv"), label="At open (3 seasons)",
                         conv=round(sum(x["conv"] * x["games"] for x in g0) / n0, 3) if g0 else None)}
    tg = timing.get("games") or {}
    for x in tr["slots"]:
        if x["n"] >= SLOT_MIN_N and (x["k"] in (tr["best"], tr["lock"]) or x["k"] in ("o15", "o60", "o180", "o360", "t720", "t360", "t180", "t60", "t15")):
            v = [t[mk][x["k"]] for t in tg.values() if x["k"] in (t.get(mk) or {})]
            rows[x["k"]] = dict(games=x["n"], clv=x["clv"], label=x["label"],
                                toward=round(float(np.mean([q[2] > 0 for q in v])), 3) if v else None,
                                conv=round(float(np.mean([q[2] for q in v]) / max(np.mean([q[1] for q in v]), 0.1)), 3) if v else None)
    return rows


LIVE_GROUPS = [(SP, "spread"), (SP, "total")] + FROM_CUKEY
HRS_BANDS = [(24, None, "24h+ before tip"), (12, 24, "12-24h before"), (6, 12, "6-12h before"), (2, 6, "2-6h before"), (0, 2, "Under 2h before")]


def _toward(b):
    """How far the close moved our way after we locked (NCAAB points; NHL and moneylines in win-% points). None until closed."""
    if not b.get("close_final") or b.get("close") is None and b["mkt"] != "ml":
        return None
    if b["mkt"] == "ml":
        from .model import side_q
        g = b.get("_close_ml")
        return None if g is None else (side_q("ml", g, b["side"]) - side_q("ml", b["cur"], b["side"])) * 100
    if b["sport"] != SP:                     # NHL totals: win-% with the price counted (o5.5 -130 -> o6.5 +160 is a small move)
        from .model import side_q
        be, q0 = am_prob(b["price"]), side_q(b["mkt"], b["cur"], b["side"])
        return None if b.get("clv") is None or be is None or q0 is None else (b["clv"] + be - q0) * 100
    return (b["close"] - b["line"]) * (-1 if b["side"] in ("home", "under") else 1)


def track_ncaab(a, games, pre, w):
    """Market agreement: our NCAAB call on every game at the first line we see (bet or not)."""
    n = 0
    for g in games:
        if not AG._new(a, SP, g):
            continue
        r = pre.get(g["id"])
        if not r or not r.get("d1"):
            continue
        s0 = g["snaps"][0]
        fr = fair(w, g, r, _inj_pair(g, s0[0]))
        pt = parts(w, g, r, _inj_pair(g, s0[0]))
        for mk in ("spread", "total"):
            k = f"{SP}|{g['id']}|{mk}"
            cur = cur_of(s0, mk)
            if k in a["calls"] or not cur or cur[1] is None or cur[2] is None:
                continue
            side, gap = pick(mk, fr, cur)
            AG._put(a, SP, g, mk, side, gap, cur, dict(fair=round(-fr["margin"], 1) if mk == "spread" else round(fr["total"], 1),
                                                       elig=eligible(mk, r) and not (mk == "spread" and abs(cur[0]) >= MAX_SPREAD_LINE),
                                                       xc=pt[mk] if pt else None))
            n += 1
    return n


def live_models(allb, by_id, now, agree=None):
    """Each Bet Slip market: confidence and CLV from the bets it has locked; market agreement (strength, and how much
    to trust our number vs the market) from every game with a line since tracking began, bet or not. Nothing from
    backtests. -> (models {sport: {mkt: ...}}, history rows)."""
    from .model import norm
    out, hist = {}, []
    for sp, mk in LIVE_GROUPS:
        bs = [b for b in allb if b["sport"] == sp and b["mkt"] == mk and b.get("result") != "void"]
        done = sorted([b for b in bs if b.get("close_final") and b.get("clv") is not None], key=lambda b: b["start"])
        for b in done:
            if mk == "ml":
                g = by_id.get((sp, b["gid"])) or {}
                b["_close_ml"] = norm("ml", (g.get("close") or {}).get("ml"))
        def stats(v):
            n = len(v)
            if n < 2:
                return dict(n=n, clv=(round(v[0], 4) if n else None), se=None, p=None)
            m = float(np.mean(v)); se = float(np.std(v, ddof=1) / math.sqrt(n))
            return dict(n=n, clv=round(m, 4), se=round(se, 4), p=round(ncdf(m / se), 4) if se > 0 else None)
        st = stats([b["clv"] for b in done])
        tw = [t for t in (_toward(b) for b in done) if t is not None]
        daily, by_d = [], defaultdict(list)
        for b in done:
            by_d[b["date"]].append(b["clv"])
        run = []
        for d in sorted(by_d):
            run += by_d[d]
            daily.append(dict(d=d, n=len(by_d[d]), clv=round(float(np.mean(by_d[d])), 4)))
            s2 = stats(run)
            if s2["p"] is not None:
                hist.append(dict(date=d, sport=sp, mkt=mk, p=s2["p"], clv=s2["clv"], n=s2["n"]))
        by_cp = {}
        for lo, hi, lab in HRS_BANDS:
            v = [b for b in done if b.get("locked_at") and lo <= (parse_t(b["start"]) - parse_t(b["locked_at"])).total_seconds() / 3600 < (hi or 1e9)]
            if not v:
                continue
            t = [x for x in (_toward(b) for b in v) if x is not None]
            gp = [b["gap"] for b in v if b.get("gap")]
            by_cp[lab] = dict(label=lab, games=len(v), n=len(v), clv=round(float(np.mean([b["clv"] for b in v])), 4),
                              toward=round(sum(1 for x in t if x > 0) / len(t), 3) if t else None,
                              conv=round(float(np.mean(t)) / float(np.mean(gp)), 3) if t and gp and np.mean(gp) > 0 else None)
        gaps = []
        if sp == SP:
            for lo, hi in ((5, 6), (6, 7), (7, 8), (8, 10), (10, None)):
                v = [b for b in done if b.get("gap") is not None and lo <= b["gap"] < (hi or 99)]
                if not v:
                    continue
                t = [x for x in (_toward(b) for b in v) if x is not None]
                gaps.append(dict(lo=lo, hi=hi, games=len(v), bet=True, clv=round(float(np.mean([b["clv"] for b in v])), 4),
                                 toward=round(sum(1 for x in t if x > 0) / len(t), 3) if t else 0, away=round(sum(1 for x in t if x < 0) / len(t), 3) if t else 0))
        for b in done:
            b.pop("_close_ml", None)
        p = st["p"]             # confidence: from the bets this market has locked
        status = "Learning" if st["n"] < 10 else "Proven" if p >= .95 and st["n"] >= 100 else "High" if p >= .85 else "Medium" if p >= .6 else "Low"
        ag = AG.stats(agree, sp, mk) if agree else dict(games=0, p=None, trust=None, daily=[], bands=[], pending=0)   # strength: every game
        rule = (f"{RULES[mk]['min_gap']:g}+ pts from our number" if sp == SP else f"{C.EDGE_MIN_EXP_CLV * 100:g}%+ expected CLV")
        out.setdefault(sp, {})[mk] = dict(status=status, live=True, src="live", lock_label="Locks on edge", rule_text=rule,
                                          eval=dict(clv=st["clv"], clv_n=st["n"], p=p, se=st["se"], open=len(bs) - len(done), agree=ag,
                                                    toward=round(sum(1 for x in tw if x > 0) / len(tw), 3) if tw else None,
                                                    conv=(round(float(np.mean(tw)) / float(np.mean([b["gap"] for b in done if b.get("gap")])), 3)
                                                          if tw and any(b.get("gap") for b in done) else None),
                                                    daily=daily[-400:], by_cp=by_cp, gaps=gaps, seasons={}))
    return out, hist


def export(now, games, pre, table, meta, mdl, trate, bets, decided, ct, state, cukey=None, xb=None, agree=None):
    timing = load(P_TIME, {})
    models = {}
    for mk in ("spread", "total"):
        md = mdl["models"][mk]
        p = md.get("p")
        status = "Proven" if p is not None and p >= .95 and md["clv_n"] >= 300 else "High" if p is not None and p >= .9 else \
            "Medium" if p is not None and p >= .75 else "Low"
        models[mk] = dict(status=status, live=True, rule=RULES[mk], weights=mdl["w"].get(mk + "_m", mdl["w"][mk]), sd=round(mdl["sd"][mk], 2),
                          eval=dict(clv=md["clv"], clv_n=md["clv_n"], p=p, se=md.get("se"), toward=md.get("toward"), daily=md["daily"][-400:],
                                    sweet=trate[mk]["lock"], gaps=md["gaps"], seasons=md.get("seasons"), edge_fit=md.get("edge_fit"),
                                    by_cp=_agree(mk, md, timing, trate[mk])),
                          timing=trate[mk])
    hist = [dict(date=h["date"], sport=SP, mkt=mk, p=h["p"], clv=h["clv"], n=h["n"]) for mk in ("spread", "total") for h in mdl["models"][mk]["hist"]]
    xm, xh, xp, xo, xt = from_cukey(cukey, now)
    allb = list(bets.values()) + list((xb or {}).values())
    by_id = {(SP, g["id"]): g for g in games}
    for sp_, gs_ in ((cukey or {}).get("games") or {}).items():
        by_id.update({(sp_, g["id"]): g for g in gs_ or []})
    lm, lh = live_models(allb, by_id, now, agree)
    models, hist = lm.get(SP, {}), lh
    adp = state.get("adapt") or {}
    for mk in ("spread", "total"):
        if mk in models and mk in adp:
            models[mk]["adapt"] = dict(adp[mk], log=[x for x in adp.get("log", []) if x["mkt"] == mk][-10:])
            models[mk]["rule_text"] = f"{adp[mk]['min_gap']:g}+ pts from our number"
    xm = {sp_: lm.get(sp_, {}) for sp_ in xm} if xm else {sp_: v for sp_, v in lm.items() if sp_ != SP}
    for sp_, ms_ in [(SP, models)] + list(xm.items()):
        for mk_, m_ in (ms_ or {}).items():
            if isinstance(m_, dict):
                m_["tracking"] = (sp_, mk_) not in LIVE
    xh = []
    pl = planned(games, pre, trate, bets, decided, now)
    for e in xp:                                   # merge Cukey's lock windows into ours
        m = next((q for q in pl if q["slot"] == e["slot"]), None)
        if m:
            m["games"] += e["games"]
            m["sports"].update(e["sports"])
            m["mkts"].update(e["mkts"])
        else:
            pl.append(e)
    pl.sort(key=lambda e: e["slot"])
    out = dict(updated=now.isoformat(timespec="seconds"), live_from=state["live_from"], unit=UNIT, day_reset_hour=C.DAY_RESET_HOUR,
               sports=[dict(key=SP, label="NCAAB", spread=True)] + [dict(key=sp, label=C.SPORTS[sp]["label"], spread=False) for sp in xm],
               hold={}, bets=sorted([b for b in allb if not b.get("track")], key=lambda b: (b["date"], b["start"], b["key"])), clv_today=ct,
               tracking=sorted([b for b in allb if b.get("track")], key=lambda b: (b["date"], b["start"], b["key"]), reverse=True),
               live_markets=[f"{a}|{b}" for a, b in sorted(LIVE)], spread_units=SPREAD_UNITS, total_units=TOTAL_UNITS,
               kelly=dict(kelly(mdl["models"], {b["key"]: b for b in allb if b.get("sport") == SP}), hist=state.get("kelly_hist", {})),
               planned=[], waiting=dict(n=0),
               models={SP: models, **xm}, history=hist + xh, opens=xo,
               features=dict(spread=[dict(key=k, name=n, desc=d) for k, n, d in (S_FEAT_M if "spread_m" in mdl["w"] else S_FEAT)],
                             total=[dict(key=k, name=n, desc=d) for k, n, d in (T_FEAT_M if "total_m" in mdl["w"] else T_FEAT)]),
               teams={SP: table[:400], **xt}, league=meta, rules=RULES, slots=dict(default=DEFAULT_SLOT, min_n=SLOT_MIN_N, trust_n=TRUST_N, trust_days=TRUST_DAYS),
               slip_opens={mk: dict(o, text=clock_of(o["off"])) for mk, o in (state.get("opens") or {}).items()})
    save(OUT, out)
