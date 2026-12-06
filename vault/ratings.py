"""Team ratings, rebuilt every run from stored games, walking forward in time so a game's own result never leaks in.

For every game it records what was knowable before tip:
  pts      Elo-style offense/defense in points -> a points spread and total
  eff      efficiency ratings, the KenPom idea built from ESPN box scores:
             basketball  adjusted points per 100 possessions (offense & defense) and adjusted tempo
             football    adjusted yards per play (offense & defense)
             hockey      adjusted shots for/against
  elo      classic win/loss Elo with a margin-of-victory multiplier (538-style), as a points-equivalent spread
  form     how each team has run vs its own rating lately (last ~5 games, exponentially weighted)
  rest     days since each team last played (back-to-backs flagged)
  absent   for finished games: regulars who actually sat (from the box score) - what the fair-line model learns from
Also returns the current table of every team's ratings for the page."""
import math

from . import config as C, news
from .util import parse_t

ELO_K = {"nfl": 20, "ncaaf": 22, "nba": 18, "ncaab": 22, "nhl": 8, "epl": 20}
ELO_PTS = {"nfl": 25.0, "ncaaf": 22.0, "nba": 28.0, "ncaab": 26.0, "nhl": 140.0, "epl": 160.0}   # Elo points per point of spread
FORM_A = 0.3


def build(games, sport, with_table=False, known_before=None):
    """known_before: a datetime. Results of games that hadn't finished by then (start + 4h) are ignored, so every
    rating is what Cukey would have known at that moment (used to rebuild past lock decisions without hindsight)."""
    if C.SPORTS[sport].get("tennis"):
        from . import tennis
        return tennis.build(games, sport, with_table, known_before)
    cfg = C.SPORTS[sport]
    k, hfa, cap = cfg["k"], cfg["hfa"], 2.5 * cfg["sd"]
    O, Dd, N, ELO, FORM, LAST = {}, {}, {}, {}, {}, {}
    EO, ED, TP = {}, {}, {}          # efficiency offense / defense (relative), tempo (relative)
    mu = None
    em, tm = None, None              # league average efficiency (per 100 / ypp / shots) and tempo
    pre = {}
    gs = sorted(games, key=lambda g: g["start"])
    tv_all = news.team_values(gs, sport)
    prev_t = None
    for g in gs:
        h, a = g["home"]["id"], g["away"]["id"]
        st = parse_t(g["start"])
        if prev_t is not None and (st - prev_t).days >= 100 and N:
            keep = C.CARRYOVER[sport]               # offseason: every rating keeps only part of its distance from average
            for D_ in (O, Dd, EO, ED, TP):
                for t in D_:
                    D_[t] *= keep
            for t in ELO:
                ELO[t] = 1500.0 + (ELO[t] - 1500.0) * keep
            FORM.clear()
            LAST.clear()
            for t in N:
                N[t] = min(N[t], 10)                # last year counts, but less than this year
        prev_t = st
        ha = 0.0 if g.get("neutral") else hfa
        rec = dict(games=min(N.get(h, 0), N.get(a, 0)))
        if mu is not None:
            ph = mu + O.get(h, 0) - Dd.get(a, 0) + ha / 2
            pa = mu + O.get(a, 0) - Dd.get(h, 0) - ha / 2
            rec.update(line=round(-(ph - pa), 2), total=round(ph + pa, 2))
        else:
            ph = pa = None
        if em is not None:
            if sport in ("nba", "ncaab"):
                poss = (tm + TP.get(h, 0) + TP.get(a, 0))
                eh = em + EO.get(h, 0) - ED.get(a, 0)
                ea = em + EO.get(a, 0) - ED.get(h, 0)
                rec.update(eff_line=round(-((eh - ea) * poss / 100 + ha), 2), eff_total=round((eh + ea) * poss / 100, 2), tempo=round(poss, 1))
            else:
                eh = em + EO.get(h, 0) - ED.get(a, 0)
                ea = em + EO.get(a, 0) - ED.get(h, 0)
                rec.update(eff=round(eh - ea, 3), eff_sum=round(eh + ea, 3))
        eh_ = ELO.get(h, 1500.0) + (0 if g.get("neutral") else hfa * ELO_PTS[sport])
        rec["elo_line"] = round(-(eh_ - ELO.get(a, 1500.0)) / ELO_PTS[sport], 2)
        rec["form"] = round(FORM.get(h, 0) - FORM.get(a, 0), 2)
        rh = min(7, (st - LAST[h]).total_seconds() / 86400) if h in LAST else 7
        ra = min(7, (st - LAST[a]).total_seconds() / 86400) if a in LAST else 7
        rec.update(rest=round(rh - ra, 1), b2b_h=1.0 if rh < 1.6 else 0.0, b2b_a=1.0 if ra < 1.6 else 0.0)
        r = g.get("result") or {}
        if r.get("hs") is not None and g.get("box"):
            ab = news.realized(sport, g, tv_all)
            if ab.get("home") is not None and ab.get("away") is not None:
                rec["absent"] = [ab["home"][0], ab["away"][0], ab["home"][1], ab["away"][1]]
        pre[g["id"]] = rec
        if known_before is not None and (st - known_before).total_seconds() > -4 * 3600:
            LAST[h] = LAST[a] = st                  # on the schedule (rest days), but its result wasn't known yet
            continue
        if r.get("hs") is None:
            continue
        hs, as_ = r["hs"], r["as"]
        LAST[h] = LAST[a] = st
        if mu is None:
            mu = (hs + as_) / 2
        else:
            # points ratings
            eh = max(-cap, min(cap, hs - ph))
            ea = max(-cap, min(cap, as_ - pa))
            O[h] = O.get(h, 0) + k * eh; Dd[a] = Dd.get(a, 0) - k * eh
            O[a] = O.get(a, 0) + k * ea; Dd[h] = Dd.get(h, 0) - k * ea
            mu += 0.02 * ((hs + as_) / 2 - mu)
            # form: margin vs the points model's expectation
            res_h = (hs - as_) - (ph - pa)
            FORM[h] = (1 - FORM_A) * FORM.get(h, 0) + FORM_A * res_h
            FORM[a] = (1 - FORM_A) * FORM.get(a, 0) - FORM_A * res_h
        N[h] = N.get(h, 0) + 1; N[a] = N.get(a, 0) + 1
        # Elo with margin-of-victory multiplier
        diff = eh_ - ELO.get(a, 1500.0)
        exp = 1 / (1 + 10 ** (-diff / 400))
        out = 1.0 if hs > as_ else 0.0 if as_ > hs else 0.5
        mov = math.log(abs(hs - as_) + 1) * 2.2 / (abs(diff) * 0.001 + 2.2) if hs != as_ else 1.0
        dlt = ELO_K[sport] * mov * (out - exp)
        ELO[h] = ELO.get(h, 1500.0) + dlt
        ELO[a] = ELO.get(a, 1500.0) - dlt
        # efficiency ratings from the box score
        bh, ba = (g.get("box") or {}).get(h) or {}, (g.get("box") or {}).get(a) or {}
        if sport in ("nba", "ncaab") and bh.get("poss") and ba.get("poss"):
            poss = (bh["poss"] + ba["poss"]) / 2
            oh, oa = 100 * hs / poss, 100 * as_ / poss
            if em is None:
                em, tm = (oh + oa) / 2, poss
            else:
                kk = 0.08 if sport == "ncaab" else 0.06
                ph_e = em + EO.get(h, 0) - ED.get(a, 0) + 100 * (ha / 2) / poss
                pa_e = em + EO.get(a, 0) - ED.get(h, 0) - 100 * (ha / 2) / poss
                x, y = max(-40, min(40, oh - ph_e)), max(-40, min(40, oa - pa_e))
                EO[h] = EO.get(h, 0) + kk * x; ED[a] = ED.get(a, 0) - kk * x
                EO[a] = EO.get(a, 0) + kk * y; ED[h] = ED.get(h, 0) - kk * y
                pt = tm + TP.get(h, 0) + TP.get(a, 0)
                z = max(-15, min(15, poss - pt))
                TP[h] = TP.get(h, 0) + 0.05 * z; TP[a] = TP.get(a, 0) + 0.05 * z
                em += 0.01 * ((oh + oa) / 2 - em); tm += 0.01 * (poss - tm)
        else:
            key = "ypp" if sport in ("nfl", "ncaaf") else "shots" if sport in ("nhl", "epl") else None
            if key and bh.get(key) is not None and ba.get(key) is not None:
                vh, va = bh[key], ba[key]
                if em is None:
                    em = (vh + va) / 2
                else:
                    kk = 0.12 if key == "ypp" else 0.06
                    x = vh - (em + EO.get(h, 0) - ED.get(a, 0))
                    y = va - (em + EO.get(a, 0) - ED.get(h, 0))
                    EO[h] = EO.get(h, 0) + kk * x; ED[a] = ED.get(a, 0) - kk * x
                    EO[a] = EO.get(a, 0) + kk * y; ED[h] = ED.get(h, 0) - kk * y
                    em += 0.01 * ((vh + va) / 2 - em)
    if not with_table:
        return pre
    names = {}
    for g in gs:
        for s in ("home", "away"):
            names[g[s]["id"]] = g[s]
    table = []
    for tid, n in N.items():
        t = names.get(tid) or {}
        row = dict(id=tid, abbr=t.get("abbr"), name=t.get("short") or t.get("name"), logo=t.get("logo"), games=n,
                   off=round(O.get(tid, 0), 2), deff=round(Dd.get(tid, 0), 2), net=round(O.get(tid, 0) + Dd.get(tid, 0), 2),
                   elo=round(ELO.get(tid, 1500.0)), form=round(FORM.get(tid, 0), 2))
        if em is not None and (tid in EO or tid in ED):
            row.update(adj_o=round(em + EO.get(tid, 0), 2), adj_d=round(em - ED.get(tid, 0), 2), adj_em=round(EO.get(tid, 0) + ED.get(tid, 0), 2))
            if sport in ("nba", "ncaab"):
                row["tempo"] = round(tm + TP.get(tid, 0), 1)
        table.append(row)
    table.sort(key=lambda r: -(r.get("adj_em") if r.get("adj_em") is not None else r["net"]))
    return pre, table
