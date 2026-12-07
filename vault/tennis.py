"""Tennis player ratings, walked forward match by match (no match sees its own result).

Two tracks per player, each overall and per surface (hard / clay / grass):
  1. Point rating: the share of points a player wins against an average opponent. Updated from each match's
     real points won (serve + return points, from Jeff Sackmann's match stats), or when a match has no stats,
     from games won (set scores from ESPN), scaled down to point terms. A 7-6 7-6 win counts as nearly even;
     a 6-1 6-1 win counts big. Much more informative than win/loss alone.
  2. Elo on wins and losses (a stabilizer).
Win %: the point ratings set each player's chance of winning a point on serve, and a standard point -> game ->
set -> match model turns that into a match win % (best of 5 at ATP Grand Slams, else best of 3). Blended
70/30 with the Elo win %. Players are matched by name, so Sackmann's pre-Kalshi history warms ratings up.
pre[match] = {p, p_point, p_elo, dom (point-share edge), games (fewer matches of the two), surface, bo}."""
import json, math, os, unicodedata
from functools import lru_cache

from . import config as C
from .util import parse_t

BASE_SPW = {"atp": 0.64, "wta": 0.56, "atpc": 0.64, "wtac": 0.56}      # average share of serve points won on each tour
TOUR_OF = {"atpc": "atp", "wtac": "wta"}     # Challenger / WTA 125 players also play the tour: their tour results count too
GAMES_TO_POINTS = 0.36                       # games-won share edge -> points-won share edge (typical ratio)
W_POINT = 0.7


def key(name):
    n = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    return " ".join("".join(ch if ch.isalpha() else " " for ch in n).split())


def surface(start):
    t = parse_t(start)
    md = t.month * 100 + t.day
    if 401 <= md <= 607:
        return "clay"
    if 608 <= md <= 715:
        return "grass"
    return "hard"


def best_of(sport, start):
    if sport != "atp":
        return 3
    t = parse_t(start)
    md = t.month * 100 + t.day
    return 5 if (112 <= md <= 201 or 524 <= md <= 608 or 629 <= md <= 713 or 824 <= md <= 908) else 3


# ---------- point -> match probability ----------
@lru_cache(maxsize=None)
def _game(p):
    q = 1 - p
    deuce = p * p / (1 - 2 * p * q)
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * p ** 3 * q ** 3 * deuce


@lru_cache(maxsize=None)
def _tiebreak(pa, pb):
    """A wins a first-to-7 (win by 2) tiebreak; A serves point 1, then serve alternates every two points."""
    memo = {}

    def f(a, b):
        if (a, b) in memo:
            return memo[(a, b)]
        if a >= 7 and a - b >= 2:
            return 1.0
        if b >= 7 and b - a >= 2:
            return 0.0
        if a == b and a >= 6:
            w, l = pa * (1 - pb), (1 - pa) * pb
            v = w / (w + l) if w + l else 0.5
        else:
            n = a + b
            p = pa if n % 4 in (0, 3) else 1 - pb
            v = p * f(a + 1, b) + (1 - p) * f(a, b + 1)
        memo[(a, b)] = v
        return v
    return f(0, 0)


@lru_cache(maxsize=None)
def _set(pa, pb):
    ga, gb = _game(pa), _game(pb)
    memo = {}

    def f(a, b, a_serves):
        k = (a, b, a_serves)
        if k in memo:
            return memo[k]
        if (a == 6 and b <= 4) or a == 7:
            return 1.0
        if (b == 6 and a <= 4) or b == 7:
            return 0.0
        if a == 6 and b == 6:
            v = _tiebreak(pa, pb) if a_serves else 1 - _tiebreak(pb, pa)
        else:
            p = ga if a_serves else 1 - gb
            v = p * f(a + 1, b, not a_serves) + (1 - p) * f(a, b + 1, not a_serves)
        memo[k] = v
        return v
    return 0.5 * (f(0, 0, True) + f(0, 0, False))


def match_prob(pa, pb, bo=3):
    pa, pb = round(min(max(pa, 0.3), 0.9), 3), round(min(max(pb, 0.3), 0.9), 3)
    s = _set(pa, pb)
    if bo == 5:
        return s ** 3 * (1 + 3 * (1 - s) + 6 * (1 - s) ** 2)
    return s * s * (3 - 2 * s)


# ---------- ratings ----------
def history(sport):
    """Sackmann matches stored by the backfill (data/tennis_history_<sport>.json), used to warm ratings up."""
    try:
        with open(os.path.join(C.DATA, f"tennis_history_{sport}.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def tour_rows(sport, since):
    """Challenger / WTA 125 ratings also learn from the same players' tour-level matches Cukey stores (ATP / WTA),
    each counted 3 hours after its start (when it would be finished)."""
    tour = TOUR_OF.get(sport)
    if not tour:
        return []
    from datetime import timedelta
    from .store import Store
    out = []
    for g in Store().all(tour):
        r = g.get("result") or {}
        if r.get("hs") is None or g["start"] < since:
            continue
        hw = r["hs"] > r["as"]
        w, l = (g["home"], g["away"]) if hw else (g["away"], g["home"])
        pw, gw = g.get("points_won"), g.get("games_won")
        row = dict(d=g["start"][:10], w=w.get("name") or w.get("short"), l=l.get("name") or l.get("short"), surface=None,
                   pw=(pw[0] if hw else pw[1]) if pw else None, pl=(pw[1] if hw else pw[0]) if pw else None,
                   gw=(gw[0] if hw else gw[1]) if gw else None, gl=(gw[1] if hw else gw[0]) if gw else None)
        out.append((( parse_t(g["start"]) + timedelta(hours=3)).isoformat(timespec="minutes"), row))
    return out


def _k(n, lo):
    return max(lo, 2.0 / (n + 4))


def _ep(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def _lg(q):
    q = max(min(q, 0.999), 0.001)
    return math.log(q / (1 - q))


def build(games, sport, with_table=False, known_before=None):
    base = BASE_SPW.get(sport, 0.6)
    R, RS, N, NS, E, NE, names = {}, {}, {}, {}, {}, {}, {}
    pre = {}
    first = min((g["start"] for g in games), default="9999")
    items = [("h", h["d"] + "T12:00-05:00", h) for h in history(sport) if h["d"] < first[:10]]
    items += [("h", t, h) for t, h in tour_rows(sport, first)]
    items += [("g", g["start"], g) for g in games]
    items.sort(key=lambda x: x[1])
    for kind, start, x in items:
        share = None
        if kind == "h":
            a, b, sf = key(x["w"]), key(x["l"]), x.get("surface") or surface(start)
            out = 1.0
            if x.get("pw") is not None and x["pw"] + x["pl"] > 0:
                share = x["pw"] / (x["pw"] + x["pl"])
            elif x.get("gw") is not None and x["gw"] + x["gl"] > 0:
                share = 0.5 + (x["gw"] / (x["gw"] + x["gl"]) - 0.5) * GAMES_TO_POINTS
        else:
            g = x
            a, b = key(g["home"].get("name") or g["home"].get("short")), key(g["away"].get("name") or g["away"].get("short"))
            names[a], names[b] = g["home"], g["away"]
            sf = surface(start)
        ra, rb = R.get(a, 0.0), R.get(b, 0.0)
        sa, sb = RS.get((a, sf), ra), RS.get((b, sf), rb)
        wa, wb = min(NS.get((a, sf), 0), 20) / 40, min(NS.get((b, sf), 0), 20) / 40
        da, db = (1 - wa) * ra + wa * sa, (1 - wb) * rb + wb * sb
        ea, eb = E.get(a, 1500.0), E.get(b, 1500.0)
        if kind == "g":
            dom = da - db
            bo = best_of(sport, start)
            p_pt = match_prob(base + dom, base - dom, bo)
            p_el = _ep(ea, eb)
            p = 1 / (1 + math.exp(-(W_POINT * _lg(p_pt) + (1 - W_POINT) * _lg(p_el))))
            pre[g["id"]] = dict(p=round(p, 4), p_point=round(p_pt, 4), p_elo=round(p_el, 4), dom=round(dom, 4),
                                games=min(N.get(a, 0), N.get(b, 0)), surface=sf, bo=bo)
            r = g.get("result") or {}
            if r.get("hs") is None:
                continue
            if known_before is not None and (parse_t(start) - known_before).total_seconds() > -4 * 3600:
                continue                            # result not known yet at that moment
            out = 1.0 if r["hs"] > r["as"] else 0.0
            pw, gw = g.get("points_won"), g.get("games_won")
            if pw and sum(pw) > 0:
                share = pw[0] / (pw[0] + pw[1])
            elif gw and sum(gw) > 0:
                share = 0.5 + (gw[0] / (gw[0] + gw[1]) - 0.5) * GAMES_TO_POINTS
        if share is not None:                       # point ratings move toward what the match showed
            exp = 0.5 + (da - db)
            R[a] = ra + _k(N.get(a, 0), 0.04) * (share - exp) * 0.5
            R[b] = rb - _k(N.get(b, 0), 0.04) * (share - exp) * 0.5
            exp_s = 0.5 + (sa - sb)
            RS[(a, sf)] = sa + _k(NS.get((a, sf), 0), 0.06) * (share - exp_s) * 0.5
            RS[(b, sf)] = sb - _k(NS.get((b, sf), 0), 0.06) * (share - exp_s) * 0.5
        pe = _ep(ea, eb)
        ke = lambda n: 250.0 / (n + 5) ** 0.4
        E[a], E[b] = ea + ke(NE.get(a, 0)) * (out - pe), eb - ke(NE.get(b, 0)) * (out - pe)
        for pl in (a, b):
            N[pl] = N.get(pl, 0) + 1
            NS[(pl, sf)] = NS.get((pl, sf), 0) + 1
            NE[pl] = NE.get(pl, 0) + 1
    if sport in MARKET_ANCHORED:
        _market_blend(games, sport, pre, known_before)
    if not with_table:
        return pre
    table = []
    for pid in names:
        t = names[pid]
        table.append(dict(id=pid, abbr=t.get("abbr"), name=t.get("name") or t.get("short"), logo=None, games=N.get(pid, 0),
                          elo=round(E.get(pid, 1500.0)), dom=round(R.get(pid, 0.0), 4),
                          hard=round(RS.get((pid, "hard"), R.get(pid, 0.0)), 4), clay=round(RS.get((pid, "clay"), R.get(pid, 0.0)), 4),
                          grass=round(RS.get((pid, "grass"), R.get(pid, 0.0)), 4)))
    table.sort(key=lambda r: -r["dom"])
    return pre, table


# ---------- Challenger / WTA 125: market-anchored fair line ----------
# Walk-forward tests showed Kalshi's opening price already holds almost everything the player ratings know
# (ratings alone: log loss 0.648 vs the opener's 0.574 on Challengers). So for these tours the fair win % starts
# from the opening price and only adjusts it by what the market has tended to under-weight, with every weight
# learned from earlier months only:
#   - the opener itself, stretched or shrunk (Kalshi openers are a bit too close to 50/50: favorites win more)
#   - where the point/Elo ratings disagree with the opener
#   - each player's last 10 results vs. what their opening prices said (form the market hasn't caught up with)
#   - back-to-back days (one player played yesterday, the other didn't)
# Until 800 earlier matches exist, the fair line is the opener itself (no edge claimed).
MARKET_ANCHORED = {"atpc", "wtac"}
BLEND_MIN_TRAIN = 800
BLEND_L2 = 5.0


def _nv(ml):
    if not ml or ml[0] is None or ml[1] is None:
        return None
    pa = 100 / (ml[0] + 100) if ml[0] > 0 else -ml[0] / (-ml[0] + 100)
    pb = 100 / (ml[1] + 100) if ml[1] > 0 else -ml[1] / (-ml[1] + 100)
    return pa / (pa + pb) if pa + pb > 0 else None


def _fit_blend(X, y):
    import numpy as np
    prior = np.array([1.0, 0, 0, 0, 0])
    w = prior.copy()
    for _ in range(40):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - BLEND_L2 * (w - prior)
        H = (X.T * (p * (1 - p))) @ X + BLEND_L2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return w


def _market_blend(games, sport, pre, known_before=None):
    import numpy as np
    from datetime import timedelta
    from collections import defaultdict
    res, last = defaultdict(list), {}
    rows = []                                   # (game, features, y or None, time its result is known)
    pending = []                                # results not yet folded into form (kept until 4h after start)
    for g in sorted(games, key=lambda x: x["start"]):
        t = parse_t(g["start"])
        while pending and pending[0][0] <= t:   # fold in results known by now (4h after their start)
            _, a_, b_, ya, po_ = pending.pop(0)
            res[a_].append(ya - po_)
            res[b_].append((1 - ya) - (1 - po_))
        po = _nv((g.get("espn_open") or {}).get("ml"))
        if po is None or g["id"] not in pre:
            continue
        a, b = key(g["home"].get("name") or g["home"].get("short")), key(g["away"].get("name") or g["away"].get("short"))
        d = t.date()
        b2b = (1 if a in last and (d - last[a]).days == 1 else 0) - (1 if b in last and (d - last[b]).days == 1 else 0)
        last[a] = last[b] = d
        x = [_lg(po), _lg(pre[g["id"]]["p"]) - _lg(po), sum(res[a][-10:]) - sum(res[b][-10:]), b2b, 1.0]
        r = g.get("result") or {}
        known_t = t + timedelta(hours=4)
        y = None
        if r.get("hs") is not None and (known_before is None or known_t <= known_before):
            y = 1.0 if r["hs"] > r["as"] else 0.0
            pending.append((known_t, a, b, y, po))
            pending.sort(key=lambda z: z[0])
        rows.append((g, x, y, known_t, po))
    W = {}
    for g, x, y, known_t, po in rows:
        m = g["start"][:7]
        if m not in W:                          # weights for this month: fit only on results known before it began
            m0 = parse_t(g["start"]).replace(day=1, hour=0, minute=0)
            tr = [(x_, y_) for _, x_, y_, kt, _ in rows if y_ is not None and kt <= m0]
            W[m] = _fit_blend(np.array([z[0] for z in tr]), np.array([z[1] for z in tr])) if len(tr) >= BLEND_MIN_TRAIN else None
        w = W[m]
        p_rate = pre[g["id"]]["p"]
        p = po if w is None else float(1 / (1 + np.exp(-np.dot(w, x))))
        pre[g["id"]].update(p=round(p, 4), p_rating=p_rate, p_open=round(po, 4), form=round(x[2], 3), b2b=x[3])
