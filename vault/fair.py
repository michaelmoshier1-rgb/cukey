"""The fair-line model: Cukey's own spread, total and win probability for every game.

It learns, from every finished game this season, how much each input is worth in points:
  efficiency rating (KenPom-style / yards per play / shots), points rating, Elo, home edge (off at neutral sites),
  recent form, rest and back-to-backs, who's out (from injury reports before tip; trained on who actually sat),
  the starting QB / goalie, and for outdoor football: wind and cold (totals).
A ridge regression on the final margin (spreads, moneylines) and final total (totals), refit daily.
Tested walk-forward against the closing line: the close is the sharpest number there is, so getting near it is the goal,
and the gap between this number and the market is the main thing the movement model uses to predict where lines go."""
import math

import numpy as np

from . import config as C, news
from .util import ncdf

S_FEAT = [("hfa", "Home edge", "1 at the home team's building, 0 at neutral sites."),
          ("eff", "Efficiency rating", "Margin from adjusted efficiency (pts/100 poss for hoops, yards/play for football, shots for hockey)."),
          ("pts", "Points rating", "Margin from the points-based offense/defense ratings."),
          ("elo", "Elo", "Margin from win/loss Elo."),
          ("form", "Recent form", "How both teams have run vs their ratings lately (home minus away)."),
          ("rest", "Rest edge", "Home days of rest minus away (capped at 7)."),
          ("b2bh", "Home back-to-back", "1 when the home team played yesterday."),
          ("b2ba", "Away back-to-back", "1 when the away team played yesterday."),
          ("inj", "Injuries", "Away players out minus home players out, in starter-units (1 = a full-time starter)."),
          ("key", "QB / goalie out", "Away starting QB/goalie out minus home (football & hockey).")]
T_FEAT = [("bias", "League scoring", "Average total."),
          ("eff", "Efficiency total", "Total from efficiency and tempo (hoops) or combined yards/play or shots."),
          ("pts", "Points total", "Total from the points ratings."),
          ("b2b", "Back-to-backs", "How many of the two teams played yesterday."),
          ("inj", "Injuries", "Players out on both teams, in starter-units."),
          ("key", "QB / goalie out", "Starting QBs/goalies out on either team."),
          ("wind", "Wind", "Outdoor football: mph over 10."),
          ("cold", "Cold", "Outdoor football: degrees under 40, in 10s.")]
MIN_GAMES = 120
RIDGE = 4.0


def _inj(r, inj):
    """[h_imp, a_imp, h_key, a_key]: injury report as of then, else (finished-game training) who actually sat."""
    if inj is not None:
        return inj
    return (r or {}).get("absent") or [0.0, 0.0, 0.0, 0.0]


def xs(sport, g, r, inj=None):
    r = r or {}
    i = _inj(r, inj)
    if sport in ("nba", "ncaab"):
        eff = -r["eff_line"] if r.get("eff_line") is not None else (-r["line"] if r.get("line") is not None else 0.0)
    else:
        eff = r.get("eff", 0.0) or 0.0
    return [0.0 if g.get("neutral") else 1.0, eff, -r["line"] if r.get("line") is not None else 0.0, -r.get("elo_line", 0.0),
            r.get("form", 0.0), r.get("rest", 0.0), r.get("b2b_h", 0.0), r.get("b2b_a", 0.0), i[1] - i[0], i[3] - i[2]]


def xt(sport, g, r, inj=None):
    r = r or {}
    i = _inj(r, inj)
    if sport in ("nba", "ncaab"):
        eff = r.get("eff_total") if r.get("eff_total") is not None else r.get("total", 0.0)
    else:
        eff = r.get("eff_sum", 0.0) or 0.0
    w = g.get("weather") or {}
    out = sport in ("nfl", "ncaaf") and not w.get("indoor")
    wind = max(0.0, (w.get("wind") or 0) - 10) if out else 0.0
    cold = max(0.0, 40 - w["temp"]) / 10 if out and w.get("temp") is not None else 0.0
    return [1.0, eff or 0.0, r.get("total", 0.0) or 0.0, r.get("b2b_h", 0.0) + r.get("b2b_a", 0.0), i[0] + i[1], i[2] + i[3], wind, cold]


def _fit(X, y, lam):
    X, y = np.array(X), np.array(y)
    L = np.eye(X.shape[1]) * lam
    if X.shape[1] and X[:, 0].std() == 0:
        L[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + L, X.T @ y)


def _rows(games, sport, ratings, mk):
    out = []
    for g in games:
        res, r = g.get("result") or {}, ratings.get(g["id"]) or {}
        if res.get("hs") is None or r.get("games", 0) < 3 or r.get("line") is None:
            continue
        cl = (g.get("close") or {}).get("spread" if mk == "spread" else "total")
        if mk == "spread":
            out.append(dict(d=g["start"][:10], x=xs(sport, g, r), y=res["hs"] - res["as"], close=-cl[0] if cl and cl[0] is not None else None))
        else:
            out.append(dict(d=g["start"][:10], x=xt(sport, g, r), y=res["hs"] + res["as"], close=cl[0] if cl and cl[0] is not None else None))
    return sorted(out, key=lambda r: r["d"])


def _eval(rows, lam):
    days = sorted({r["d"] for r in rows})[-C.EVAL_DAYS:]
    pm, pc, gap, daily = [], [], [], {}
    for d in days:
        tr = [r for r in rows if r["d"] < d]
        if len(tr) < MIN_GAMES:
            continue
        w = _fit([r["x"] for r in tr], [r["y"] for r in tr], lam)
        for r in (r for r in rows if r["d"] == d):
            p = float(np.dot(w, r["x"]))
            pm.append(abs(r["y"] - p))
            if r["close"] is not None:
                pc.append(abs(r["y"] - r["close"]))
                gap.append(abs(p - r["close"]))
                daily.setdefault(d, []).append((abs(r["y"] - p), abs(r["y"] - r["close"])))
    if not pm:
        return None
    m = lambda v: round(float(np.mean(v)), 2) if v else None
    return dict(n=len(pm), mae=m(pm), mae_close=m(pc), gap=m(gap),
                daily=[dict(d=d, mae=m([a for a, _ in v]), mae_close=m([b for _, b in v]), n=len(v)) for d, v in sorted(daily.items())])


def train(games, sport, ratings):
    out = {}
    if C.SPORTS[sport].get("tennis"):
        return out                                  # tennis: the surface Elo win % is the fair line
    for mk in ("spread", "total"):
        rows = _rows(games, sport, ratings, mk)
        res = dict(n=len(rows))
        if len(rows) >= MIN_GAMES:
            w = _fit([r["x"] for r in rows], [r["y"] for r in rows], RIDGE)
            res["weights"] = [round(float(v), 4) for v in w]
            res["eval"] = _eval(rows, RIDGE)
        out[mk] = res
    return out


def asof(games, sport, ratings):
    """For honest testing: a fair-line model refit every Monday on only the games before it. Returns fm_at(date) ->
    the fair model as it stood on that date (None before there were enough games: the ratings alone are used)."""
    from datetime import date, timedelta
    if C.SPORTS[sport].get("tennis"):
        return lambda d: None
    rs, rt = _rows(games, sport, ratings, "spread"), _rows(games, sport, ratings, "total")
    if not rs:
        return lambda d: None
    d0, d1 = date.fromisoformat(rs[0]["d"]), date.fromisoformat(rs[-1]["d"]) + timedelta(days=7)
    cut = d0 + timedelta(days=(7 - d0.weekday()) % 7 or 7)
    fits = []
    while cut <= d1:
        cs = cut.isoformat()
        ts, tt = [r for r in rs if r["d"] < cs], [r for r in rt if r["d"] < cs]
        fm = {}
        if len(ts) >= MIN_GAMES:
            fm["spread"] = {"weights": [float(v) for v in _fit([r["x"] for r in ts], [r["y"] for r in ts], RIDGE)]}
        if len(tt) >= MIN_GAMES:
            fm["total"] = {"weights": [float(v) for v in _fit([r["x"] for r in tt], [r["y"] for r in tt], RIDGE)]}
        fits.append((cs, fm or None))
        cut += timedelta(days=7)

    def fm_at(d):
        best = None
        for cs, fm in fits:
            if cs <= d:
                best = fm
            else:
                break
        return best
    return fm_at


def margin(fm, sport, g, r, inj=None):
    """Predicted home margin (fair spread = -margin). Falls back to the ratings until the model has enough games."""
    r = r or {}
    w = ((fm or {}).get("spread") or {}).get("weights")
    if w:
        return float(np.dot(w, xs(sport, g, r, inj)))
    if r.get("eff_line") is not None:
        return -r["eff_line"]
    return -r["line"] if r.get("line") is not None else None


def total(fm, sport, g, r, inj=None):
    r = r or {}
    w = ((fm or {}).get("total") or {}).get("weights")
    if w:
        return float(np.dot(w, xt(sport, g, r, inj)))
    if r.get("eff_total") is not None:
        return r["eff_total"]
    return r.get("total")


def soccer_probs(m, t):
    """Home / draw / away % from a predicted margin and total goals (independent Poisson scorelines)."""
    lh, la = max(0.15, (t + m) / 2), max(0.15, (t - m) / 2)
    ph = [math.exp(-lh) * lh ** k / math.factorial(k) for k in range(11)]
    pa = [math.exp(-la) * la ** k / math.factorial(k) for k in range(11)]
    w = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i > j)
    d = sum(ph[i] * pa[i] for i in range(11))
    return w, d, 1 - w - d


def home_prob(fm, sport, g, r, inj=None):
    if C.SPORTS[sport].get("tennis"):
        return (r or {}).get("p")
    if C.SPORTS[sport].get("soccer"):               # strength, 3-way: 0.5 + half of (home % - away %), like the market's
        m, t = margin(fm, sport, g, r, inj), total(fm, sport, g, r, inj)
        if m is None or t is None:
            return None
        w, d, l = soccer_probs(m, t)
        return 0.5 + (w - l) / 2
    m = margin(fm, sport, g, r, inj)
    return None if m is None else ncdf(m / C.SPORTS[sport]["sd"])


def card(fm, sport, g, r, inj=None):
    """What the page shows: fair spread, total, home win % and fair moneylines."""
    m, t, p = margin(fm, sport, g, r, inj), total(fm, sport, g, r, inj), home_prob(fm, sport, g, r, inj)
    am = lambda q: None if q is None or q <= 0 or q >= 1 else round(-100 * q / (1 - q)) if q >= 0.5 else round(100 * (1 - q) / q)
    return dict(line=round(-m * 2) / 2 if m is not None else None, line_x=round(-m, 2) if m is not None else None,
                total=round(t, 1) if t is not None else None, p=round(p, 4) if p is not None else None,
                ml=[am(p), am(1 - p)] if p is not None else None)
