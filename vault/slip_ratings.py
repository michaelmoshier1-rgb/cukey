"""Bet Slip: NCAAB team ratings, walked forward one day at a time, so every game is rated only on what was known
the morning it was played (no hindsight).

For every game it records (home minus away unless noted):
  kp_margin / kp_total   KenPom-style: opponent-adjusted offense & defense (points per 100 possessions) and tempo,
                         solved fresh each day over the season so far (recent games count more; last season's
                         final ratings are a fading prior)
  elo                    win/loss Elo with a margin-of-victory multiplier, as points
  hca                    this home team's own home-court edge in points (0 at neutral sites): measured from how much
                         better it has played at home than on the road/neutral, shrunk toward the league average
  luck                   actual win % minus the win % its points per possession says it should have (Pythagorean)
  sos                    average adjusted margin of the opponents it has played
  rest                   days since its last game (capped at 7)
  form                   totals: both teams' recent scoring vs our efficiency total (their last 5 games, half of
                         actual total minus kp_total each), summed. Teams running hot or cold that the season-long
                         ratings haven't caught up to yet
  absent                 finished games only: value of regulars who sat (what the fair-line model learns injuries from)
"""
import math
from collections import defaultdict
from datetime import date, timedelta

import numpy as np

from .util import parse_t

PRIOR_KEEP = 0.9      # share of last season's rating (vs average) carried in as this season's starting point
PRIOR_W = 6.0         # ... worth this many games; it fades as real games pile up
HALF_LIFE = 120.0     # days: older games this season count less ...
W_FLOOR = 0.5         # ... but never under half
ELO_K, ELO_PTS, ELO_KEEP = 25.0, 26.0, 0.6
HCA_SHRINK = 40.0     # home games' worth of league-average edge every team starts with
PYTH = 11.5
NEW_GAP = 20.0       # points/100 a team never seen in a full season starts below average, on offense and defense
FULL_MIN = 32.0
FORM_N, FORM_MIN = 5, 3     # recent form: last 5 games, once a team has 3


def season_of(d):
    return d.year if d.month >= 8 else d.year - 1


def _solve(rows, nT, prior, lg, lgT, h, iters=12, warm=None, pw=None):
    """Additive opponent adjustment. rows: arrays (t, o, off, def, poss, loc, w). Returns AdjO, AdjD, AdjT arrays."""
    t, o, off, dfn, poss, loc, w = rows
    pO, pD, pT = prior
    O = warm[0].copy() if warm is not None else pO.copy()
    D = warm[1].copy() if warm is not None else pD.copy()
    T = warm[2].copy() if warm is not None else pT.copy()
    pw = PRIOR_W if pw is None else pw
    W = np.bincount(t, weights=w, minlength=nT) + pw
    for _ in range(iters):
        O = (np.bincount(t, weights=w * (off - (D[o] - lg) - loc * h), minlength=nT) + pw * pO) / W
        D = (np.bincount(t, weights=w * (dfn - (O[o] - lg) + loc * h), minlength=nT) + pw * pD) / W
        T = (np.bincount(t, weights=w * (poss - (T[o] - lgT)), minlength=nT) + pw * pT) / W
    return O, D, T


def build(games, today=None):
    """-> (pre: {gid: features}, table: [team rows as of now], meta)"""
    gs = sorted(games, key=lambda g: g["start"])
    idx = {}
    names = {}
    for g in gs:
        for s in ("home", "away"):
            tid = g[s]["id"]
            if tid not in idx:
                idx[tid] = len(idx)
            names[tid] = g[s]
    nT = len(idx)
    by_day = defaultdict(list)
    for g in gs:
        by_day[parse_t(g["start"]).date()].append(g)
    days = sorted(by_day)
    pre = {}
    # running state
    lg, lgT, h_eff = 104.0, 68.0, 1.4          # league points/100, possessions, per-side home edge (points/100)
    prO, prD, prT = np.full(nT, lg), np.full(nT, lg), np.full(nT, lgT)
    O = D = T = None
    season, srows = None, []
    first_done = False
    seen = np.zeros(nT, bool)      # rated in an earlier season
    gcount = np.zeros(nT)
    appear = np.zeros(nT)
    elo = defaultdict(lambda: 1500.0)
    hca_res = defaultdict(float); hca_n = defaultdict(float)   # home-game residuals (decayed)
    lg_hca, lg_hca_n = 3.0, 1.0
    wl = defaultdict(lambda: [0, 0]); pf = defaultdict(float); pa = defaultdict(float)
    opps = defaultdict(list); last = {}
    mins = defaultdict(list)          # team -> list of {player: minutes} (most recent last)
    form = defaultdict(list)          # team -> (actual total - our kp_total) / 2, this season, most recent last
    for d in days:
        sea = season_of(d)
        if sea != season:
            seen |= gcount >= 10
            if O is not None:                       # new season: last season's finish becomes this season's prior
                prO = lg + PRIOR_KEEP * (O - lg); prD = lg + PRIOR_KEEP * (D - lg); prT = lgT + PRIOR_KEEP * (T - lgT)
                new = np.array([not seen[i] for i in range(nT)])
                prO[new] = lg - NEW_GAP; prD[new] = lg + NEW_GAP     # never rated: non-D1 / new programs start well below average
                first_done = True
            else:
                prO = np.full(nT, lg); prD = np.full(nT, lg); prT = np.full(nT, lgT)
            for k in list(elo):
                elo[k] = 1500.0 + ELO_KEEP * (elo[k] - 1500.0)
            for k in list(hca_res):                 # home edges carry over, at half weight
                hca_res[k] *= 0.5; hca_n[k] *= 0.5
            season, srows = sea, []
            gcount[:] = 0
            appear[:] = 0
            wl.clear(); pf.clear(); pa.clear(); opps.clear(); mins.clear(); form.clear()
            O, D, T = prO.copy(), prD.copy(), prT.copy()
        # ---- rate today's games with what was known this morning ----
        em = O - D
        d1 = lambda i: seen[i] or appear[i] >= 5        # Division I: rated last season, or 5+ games on our board this season
        for g in by_day[d]:
            h, a = idx[g["home"]["id"]], idx[g["away"]["id"]]
            hid, aid = g["home"]["id"], g["away"]["id"]
            poss = T[h] + T[a] - lgT
            eh, ea = O[h] + D[a] - lg, O[a] + D[h] - lg
            nm = (eh - ea) * poss / 100
            tot = (eh + ea) * poss / 100
            hca = 0.0 if g.get("neutral") else (lg_hca * HCA_SHRINK + hca_res[hid]) / (HCA_SHRINK + hca_n[hid])
            gp = lambda tid: wl[tid][0] + wl[tid][1]
            luck = lambda tid: (wl[tid][0] / gp(tid) - pf[tid] ** PYTH / (pf[tid] ** PYTH + pa[tid] ** PYTH)) if gp(tid) >= 3 and pf[tid] > 0 else 0.0
            sos = lambda tid, i: float(np.mean([em[j] for j in opps[tid]])) if opps[tid] else 0.0
            st = parse_t(g["start"])
            rest = lambda tid: min(7.0, (st - last[tid]).total_seconds() / 86400) if tid in last else 7.0
            r = dict(kp_margin=round(nm, 2), kp_total=round(tot, 2), tempo=round(poss, 1), hca=round(hca, 2),
                     elo=round((elo[hid] - elo[aid]) / ELO_PTS, 2), luck=round(luck(hid) - luck(aid), 3),
                     sos=round(sos(hid, h) - sos(aid, a), 2), rest=round(rest(hid) - rest(aid), 1),
                     n=min(gp(hid), gp(aid)), season=sea, d1=bool(d1(h) and d1(a)),
                     form=round(sum(float(np.mean(form[t][-FORM_N:])) for t in (hid, aid) if len(form[t]) >= FORM_MIN), 2))
            # who sat (finished games): regulars by minutes over each team's last 10 games
            res = g.get("result") or {}
            box = g.get("box") or {}
            if res.get("hs") is not None and box:
                ab = []
                for tid in (hid, aid):
                    b = box.get(tid) or {}
                    played = b.get("players") or {}
                    hist = mins[tid][-10:]
                    tot_m = defaultdict(float)
                    for mm in hist:
                        for p, m in mm.items():
                            tot_m[p] += m or 0
                    v = sum(min(1.0, m / len(hist) / FULL_MIN) for p, m in tot_m.items()
                            if hist and m / len(hist) / FULL_MIN >= 0.25 and not played.get(p)) if played else 0.0
                    ab.append(round(v, 3))
                r["absent"] = ab
            pre[g["id"]] = r
        # ---- then learn from today's finished games ----
        for g in by_day[d]:
            res = g.get("result") or {}
            if res.get("hs") is None:
                continue
            hid, aid = g["home"]["id"], g["away"]["id"]
            h, a = idx[hid], idx[aid]
            hs, as_ = float(res["hs"]), float(res["as"])
            r = pre[g["id"]]
            appear[h] += 1; appear[a] += 1
            last[hid] = last[aid] = parse_t(g["start"])
            fk = (hs + as_ - r["kp_total"]) / 2
            form[hid].append(fk); form[aid].append(fk)
            if not r["d1"]:
                continue                                # games against non-Division I teams don't count (as at KenPom)
            # Elo
            diff = elo[hid] - elo[aid] + (0 if g.get("neutral") else 3.0 * ELO_PTS)
            exp = 1 / (1 + 10 ** (-diff / 400))
            out = 1.0 if hs > as_ else 0.0 if as_ > hs else 0.5
            mov = math.log(abs(hs - as_) + 1) * 2.2 / (abs(diff) * 0.001 + 2.2)
            dl = ELO_K * mov * (out - exp)
            elo[hid] += dl; elo[aid] -= dl
            # home edge: how much better than the neutral-site number the home team did
            if not g.get("neutral") and r["n"] >= 8:
                resid = (hs - as_) - r["kp_margin"]
                hca_res[hid] += resid; hca_n[hid] += 1
                lg_hca = (lg_hca * lg_hca_n + resid) / (lg_hca_n + 1); lg_hca_n = min(lg_hca_n + 1, 3000)
            # records
            for tid, f, ag in ((hid, hs, as_), (aid, as_, hs)):
                wl[tid][0 if f > ag else 1] += 1 if f != ag else 0
            box = g.get("box") or {}
            bh, ba = box.get(hid) or {}, box.get(aid) or {}
            opps[hid].append(a); opps[aid].append(h)
            gcount[h] += 1; gcount[a] += 1
            for tid in (hid, aid):
                pl = (box.get(tid) or {}).get("players")
                if pl:
                    mins[tid].append(pl)
            if bh.get("poss") and ba.get("poss"):
                poss = (bh["poss"] + ba["poss"]) / 2
                pf[hid] += hs / poss; pa[hid] += as_ / poss; pf[aid] += as_ / poss; pa[aid] += hs / poss
                loc = 0.0 if g.get("neutral") else 1.0
                srows.append((h, a, 100 * hs / poss, 100 * as_ / poss, poss, loc, d))
                srows.append((a, h, 100 * as_ / poss, 100 * hs / poss, poss, -loc, d))
        if srows:
            arr = list(zip(*srows))
            age = np.array([(d - x).days for x in arr[6]], float)
            w = np.maximum(0.5 ** (age / HALF_LIFE), W_FLOOR)
            rows = (np.array(arr[0]), np.array(arr[1]), np.array(arr[2]), np.array(arr[3]), np.array(arr[4]), np.array(arr[5]), w)
            lg = float(np.average(rows[2], weights=w)); lgT = float(np.average(rows[4], weights=w))
            hm = rows[5] != 0
            if hm.sum() > 50:     # league home edge per side, points/100 (from raw home vs away efficiency)
                h_eff = float(np.average((rows[2] - rows[3])[hm] * rows[5][hm], weights=w[hm])) / 2
            O, D, T = _solve(rows, nT, (prO, prD, prT), lg, lgT, h_eff, iters=8, warm=(O, D, T), pw=PRIOR_W if first_done else 0.3)
    # ---- current table ----
    table = []
    if O is not None:
        em = O - D
        for tid, i in idx.items():
            gp = wl[tid][0] + wl[tid][1]
            if gp < 1:
                continue
            t = names[tid]
            luck = (wl[tid][0] / gp - pf[tid] ** PYTH / (pf[tid] ** PYTH + pa[tid] ** PYTH)) if gp >= 3 and pf[tid] > 0 else 0.0
            table.append(dict(id=tid, abbr=t.get("abbr"), name=t.get("short") or t.get("name"), logo=t.get("logo"),
                              w=wl[tid][0], l=wl[tid][1], adj_o=round(float(O[i]), 1), adj_d=round(float(D[i]), 1),
                              adj_em=round(float(em[i]), 2), tempo=round(float(T[i]), 1), elo=round(elo[tid]),
                              luck=round(luck, 3), sos=round(float(np.mean([em[j] for j in opps[tid]])) if opps[tid] else 0.0, 2),
                              hca=round((lg_hca * HCA_SHRINK + hca_res[tid]) / (HCA_SHRINK + hca_n[tid]), 2)))
        table.sort(key=lambda r: -r["adj_em"])
        for k, r in enumerate(table):
            r["rk"] = k + 1
    return pre, table, dict(lg=round(lg, 2), tempo=round(lgT, 1), hca=round(lg_hca, 2))
