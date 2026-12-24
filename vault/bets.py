"""Locked bets: taken at any 15-minute scan (outside midnight-8am ET) where the model expects the line to move
against one side by enough to beat the close after vig. One bet per side of a line, ever. Locked once,
live-tracked until tip, closed, graded, never changed."""
import os
from datetime import timedelta

from . import config as C, opens as OP
from .model import clv_ev, clv_of, cur_of, norm, predict_at, predict_live, side_q, threshold
from .util import am_dec, am_prob, load, parse_t, save

PATH = os.path.join(C.DATA, "bets.json")
CHECKED = os.path.join(C.DATA, "bets_checked.json")
INTRA = os.path.join(C.DATA, "clv_intraday")


def lock_time(g, cp, oinfo):
    """When this game locks for a market: tip minus its sweet-spot hours; for an at-open market the time that
    sport's lines are usually up (learned; see opens.py); for oN, N hours after this game's line actually went up
    (or after the usual opening time until it has). Always a clock time on the 15-minute grid."""
    if cp == "open":
        return OP.slot(g, oinfo)
    if isinstance(cp, str):
        from .model import opened_at
        t0 = opened_at(g) or OP.slot(g, oinfo)
        t = t0 + timedelta(hours=int(cp[1:]))
        t = t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0) + (timedelta(minutes=15) if t.minute % 15 or t.second else timedelta())
        return min(t, slot_of(g["start"], 1))
    return slot_of(g["start"], cp)


def open_state(g, sl, now):
    """For an at-open market: 'due' (lock now), 'wait' (not yet), or 'missed' (its line was up long before Cukey could lock)."""
    if now < sl:
        return "wait"
    s = g.get("snaps") or []
    if (now - sl).total_seconds() <= 3600:
        return "due"
    if len(s) == 1 and parse_t(s[0][0]) >= sl:      # line went up after the usual time: take its first reading
        return "due"
    return "missed"


def lock_cp(model, sport=None):
    sw = ((model or {}).get("eval") or {}).get("sweet")
    if sw is None:
        return C.LATE_LOCK_SPORTS.get(sport, C.DEFAULT_LOCK_CP)
    return sw if isinstance(sw, str) and not sw.isdigit() else int(sw)


def slot_of(start, cp):
    """Scheduled lock time: tip minus the lock hours, on the 15-minute grid the runs use."""
    t = parse_t(start) - timedelta(hours=cp)
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


BET_STATUSES = ("Medium", "High", "Proven")   # a market only bets once its walk-forward CLV says the edge is likely real


def ready(md):
    return isinstance(md, dict) and bool(md.get("weights")) and md.get("status") in BET_STATUSES


SKIPS = os.path.join(C.DATA, "skips.json")


def guard(sport, mk, md, p):
    """Loose "too good to be true" check. Returns a reason to skip, or None to bet. Only catches outliers:
    edges past a hard ceiling (bad data), or a gap to the market past this market's measured cap. A market's cap is only
    set once its own walk-forward test shows its biggest gaps losing CLV; until then nothing but the ceiling applies."""
    e = p.get("exp_clv") or 0
    if mk == "ml" and C.SPORTS[sport].get("tennis"):
        q = side_q(mk, p.get("cur"), p.get("side"))
        if q is not None and q < C.TENNIS_MIN_PROB:
            return f"market gives this side {q * 100:.0f}%: tennis never bets under {C.TENNIS_MIN_PROB * 100:.0f}% (longshots lose 20%+ on Kalshi)"
    if e > C.HARD_MAX_EXP_CLV:
        return f"edge +{e * 100:.1f}% is past the +{C.HARD_MAX_EXP_CLV * 100:.0f}% ceiling: likely bad data or news we can't see"
    cap = (((md or {}).get("eval") or {}).get("cap")) or {}
    gap = abs(p.get("gap") or 0)
    if cap.get("measured") and cap.get("gap") is not None and gap > cap["gap"]:
        return f"{gap:g} off the market, past this market's measured cap of {cap['gap']:g} (its biggest gaps lose CLV)"
    return None


def steam(g, sport, mk, now):
    """True if the line jumped hard in the last half hour while the injury report didn't change: wait it out."""
    s = g.get("snaps") or []
    cut = (now - timedelta(minutes=C.STEAM_WINDOW_MIN)).isoformat(timespec="minutes")
    before = [x for x in s if x[0] <= cut]
    if not before:
        return False
    a, b = cur_of(before[-1], mk), cur_of(s[-1], mk)
    if not a or not b:
        return False
    if mk == "ml":
        from .model import _level
        qa_, qb_ = _level("ml", a), _level("ml", b)
        if qa_ is None or qb_ is None:
            return False
        mv = abs(qb_ - qa_)
    else:
        mv = abs((b[0] or 0) - (a[0] or 0))
    lim = C.STEAM_MOVE_NHL_TOTAL if (sport == "nhl" and mk == "total") else C.STEAM_MOVE[mk]
    if mv < lim:
        return False
    news = [r for r in (g.get("inj") or []) if r[0] > cut]
    return not news


def _skip(skips, key, sport, g, mk, p, reason, now):
    if skips is None or key in skips:
        return
    tip = parse_t(g["start"])
    skips[key] = dict(key=key, sport=sport, gid=g["id"], mkt=mk, side=p["side"], line=p["line"], price=p["price"], cur=p["cur"],
                      pred=p["pred"], edge=p["exp_clv"], gap=p.get("gap"), reason=reason, at=now.isoformat(timespec="minutes"),
                      start=g["start"], date=tip.strftime("%Y-%m-%d"), game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                      away=g["away"]["abbr"], home=g["home"]["abbr"], units=C.UNIT, clv=None, live_clv=None, close_final=False,
                      close=None, result="pending", profit=None, graded_at=None)


PAIR = {"spread": "ml", "ml": "spread"}     # same-team markets: never hold both on one side


def reliability(md):
    """How much we trust a market's model: walk-forward confidence its CLV is real, then its test CLV."""
    ev = (md or {}).get("eval") or {}
    return (ev.get("p") or 0.0, ev.get("clv") if ev.get("clv") is not None else -1.0)


def _floor15(t):
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


def quiet(now):
    """Midnight to 8am ET: nothing locks."""
    lo, hi = C.NO_LOCK_HOURS
    return lo <= now.hour < hi


def slip_reset():
    """When Bet Slip's record restarted (its fresh start). Bets on Bet Slip markets from before it don't block new ones."""
    return (load(os.path.join(C.DATA, "slip", "state.json"), {}) or {}).get("reset_v2") or ""


def taken(bets, sport, gid, mk, side, since=""):
    """Once a side of a line is bet it's never bet again; the other side can still be, if it ever clears the bar.
    `since`: only bets locked at or after this time count (Bet Slip markets ignore bets from before its fresh start)."""
    return any(b["sport"] == sport and b["gid"] == gid and b["mkt"] == mk and b["side"] == side
               and (b.get("locked_at") or "") >= since for b in bets.values())


def bet_key(sport, gid, mk, side):
    return f"{sport}|{gid}|{mk}|{side}"


def opener(g, mk):
    """The opening line: ESPN's (DraftKings') opener when it has one, else the first line Cukey saw for this game."""
    o = norm(mk, (g.get("espn_open") or {}).get(mk))
    if o and o[1] is not None and o[2] is not None:
        return o
    for s in g.get("snaps") or []:
        o = cur_of(s, mk)
        if o and o[1] is not None and o[2] is not None:
            return norm(mk, o)
    return None


def off_opener(g, mk, side, cur):
    """None if `cur` is still the opening line for `side` (same number, price no more than OPEN_PRICE_TOL worse in
    win probability); else why not. Bets lock only on openers: the tested edge is at the open, and a line that has
    moved away from our number since has sharp money against it."""
    o, cur = opener(g, mk), norm(mk, cur)
    if not o or not cur:
        return "no opening line on record"
    a = side in ("home", "over")
    if mk != "ml" and o[0] != cur[0]:
        return f"line moved off the opener ({o[0]:+g} -> {cur[0]:+g})" if mk == "spread" else f"line moved off the opener ({o[0]:g} -> {cur[0]:g})"
    po, pc = am_prob(o[1] if a else o[2]), am_prob(cur[1] if a else cur[2])
    if po is None or pc is None:
        return "no price"
    if pc - po > C.OPEN_PRICE_TOL:
        return f"price moved off the opener ({o[1] if a else o[2]:+g} -> {cur[1] if a else cur[2]:+g})"
    return None


def lock_due(bets, checked, games, sport, models, ratings, now, fm=None, oinfo=None, skips=None):
    """Every 15-minute scan (outside midnight-8am ET): any game still on its OPENING line (same number, price within
    OPEN_PRICE_TOL) whose line gives a proven market an expected CLV of EDGE_MIN_EXP_CLV or more locks right then. Guards still apply: a line that just jumped
    with no injury news we can see waits a run, gaps past a market's measured cap or the hard ceiling are skipped,
    tennis never bets under 20% or inside 2h of the scheduled start. One bet per side of a line, ever; both sides of
    the same line only if each clears the bar at its own time. A team's spread and moneyline are never both held."""
    made, stamp = 0, now.isoformat(timespec="minutes")
    if sport in C.HOLD_SPORTS or quiet(now):
        return 0
    live = {mk: md for mk, md in (models or {}).items()
            if ready(md) or ((sport, mk) in C.ALWAYS_LIVE and isinstance(md, dict) and md.get("weights"))}
    if C.BET_ONLY is not None:                     # Dec 24: Mike's call, only the listed markets lock bets (rest still tracked/scored)
        live = {mk: md for mk, md in live.items() if (sport, mk) in C.BET_ONLY}
    if not live:
        return 0
    tennis = C.SPORTS[sport].get("tennis")
    reset = slip_reset()
    since = {mk: (reset if (sport, mk) in C.ALWAYS_LIVE else "") for mk in live}
    for g in games:
        if g.get("state") != "pre" or not g.get("snaps"):
            continue
        tip = parse_t(g["start"])
        hours = (tip - now).total_seconds() / 3600
        if hours <= 0 or (tennis and hours < C.TENNIS_CUTOFF_H):
            continue
        cands = []
        for mk, md in live.items():
            if steam(g, sport, mk, now):
                continue                            # line just jumped with no news we can see: look again next run
            p = predict_live(g, sport, mk, md, ratings.get(g["id"]), now, fm)
            if not p or abs(p["pred"]) < threshold(sport, mk, md.get("target", "line")) or p["exp_clv"] is None \
                    or p["exp_clv"] < C.EDGE_MIN_EXP_CLV:
                continue
            if taken(bets, sport, g["id"], mk, p["side"], since[mk]):
                continue                            # this side of this line is already bet
            why = guard(sport, mk, md, p) or off_opener(g, mk, p["side"], p["cur"])
            if why:
                _skip(skips, bet_key(sport, g["id"], mk, p["side"]), sport, g, mk, p, why, now)
                continue
            cands.append((mk, p))
        keep = []
        for mk, p in sorted(cands, key=lambda c: (reliability(live[c[0]]), c[1]["exp_clv"]), reverse=True):
            o = PAIR.get(mk)
            if o and (taken(bets, sport, g["id"], o, p["side"], since.get(o, "")) or any(k == o and q["side"] == p["side"] for k, q in keep)):
                continue                            # already holding this team in the other market
            keep.append((mk, p))
        for mk, p in keep:
            k = bet_key(sport, g["id"], mk, p["side"])
            if k in bets:
                k += "|" + stamp                    # a pre-fresh-start bet on this side keeps its own record on Cukey's page
            bets[k] = dict(key=k, sport=sport, gid=g["id"], mkt=mk, cp=p.get("cp"), slot=_floor15(now).isoformat(timespec="minutes"), locked_at=stamp,
                           side=p["side"], line=p["line"], price=p["price"], cur=p["cur"], pred=p["pred"], edge=p["exp_clv"], min_clv=C.MIN_ODDS_CLV,
                           start=g["start"], date=tip.strftime("%Y-%m-%d"), game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                           away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"),
                           tv=g.get("tv"), units=C.UNIT, clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
            made += 1
    return made


def realign(bets, checked, games, sport, models, ratings, now, fm=None, oinfo=None):
    """One-time fix for bets Cukey locked on its first run, at a time the model never picked.
    Every upcoming game in a proven market gets the decision it would have had at its real lock time:
      lock time still ahead  -> any bet is removed and the game gets a fresh look then
      lock time already past -> the decision is redone with the line the model would have seen then
                                (DraftKings' opener for opening-line markets, or the reading at that hour)."""
    oinfo = oinfo or OP.DEFAULT[sport]
    live = {} if sport in C.HOLD_SPORTS else {mk: md for mk, md in (models or {}).items() if ready(md)}
    out = dict(removed=[], relocked=[], skipped=[])
    for g in games:
        if (g.get("result") or {}).get("hs") is not None or g.get("state") in ("final", "off"):
            continue                                # only games without a final result yet (upcoming or in progress)
        tip = parse_t(g["start"])
        cands = []
        for mk, md in live.items():
            k = f"{sport}|{g['id']}|{mk}"
            old = bets.get(k)
            if old and old["result"] != "pending":
                continue
            cp = lock_cp(md, sport)
            sl = lock_time(g, cp, oinfo)
            if sl > now:
                if old:
                    out["removed"].append(k)
                    bets.pop(k)
                checked.pop(k, None)
                continue
            if old:
                bets.pop(k)
            checked[k] = sl.isoformat(timespec="minutes")
            p = predict_at(g, sport, mk, md, ratings.get(g["id"]), cp, fm)
            if not p or abs(p["pred"]) < threshold(sport, mk, md.get("target", "line")) or p["exp_clv"] < C.SIGNAL_MIN_EXP_CLV:
                out["skipped"].append(k)
                continue
            if guard(sport, mk, md, p):
                out["skipped"].append(k + " (too big)")
                continue
            cands.append((mk, md, cp, sl, p))
        keep = []
        for mk, md, cp, sl, p in sorted(cands, key=lambda c: (reliability(c[1]), c[4]["exp_clv"]), reverse=True):
            o = PAIR.get(mk)
            if o and any(c[0] == o and c[4]["side"] == p["side"] for c in keep):
                continue
            keep.append((mk, md, cp, sl, p))
        for mk, md, cp, sl, p in keep:
            k = f"{sport}|{g['id']}|{mk}"
            bets[k] = dict(key=k, sport=sport, gid=g["id"], mkt=mk, cp=cp, slot=sl.isoformat(timespec="minutes"), locked_at=sl.isoformat(timespec="minutes"),
                           side=p["side"], line=p["line"], price=p["price"], cur=p["cur"], pred=p["pred"], edge=p["exp_clv"],
                           start=g["start"], date=tip.strftime("%Y-%m-%d"), game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                           away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"),
                           tv=g.get("tv"), units=C.UNIT, clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None,
                           graded_at=None, rebuilt=f"{'DraftKings opener' if cp == 'open' else 'reading'} at its lock time (Cukey wasn't running yet)")
            out["relocked"].append(k)
    return out


def rebuild_week(bets, checked, games, sport, models, first_day, before, oinfo=None):
    """One-time: the bets Cukey would have locked on games from `first_day` on, at lock times before it went live
    (`before`), with no hindsight. Each decision uses only what was known at its lock time:
      ratings / Elo / efficiency   rebuilt from results final by then (each day's games update the next day's ratings)
      fair-line model              the weekly refit from games before the lock date
      movement model               refit on games before the lock date
      injury news                  the reports logged by then
      line                         the one the model would have seen (DraftKings' opener for at-open markets)
    Same rules as a live lock (threshold, expected CLV, guard, one team per spread/ML). Then graded like any bet."""
    from . import fair as F, ratings as R
    from .model import fit, rows_for
    oinfo = oinfo or OP.DEFAULT[sport]
    live = {} if sport in C.HOLD_SPORTS else {mk: md for mk, md in (models or {}).items() if ready(md)}
    if not live:
        return []
    fa = F.asof(games, sport, R.build(games, sport))
    rb = R.build(games, sport)
    rows = {mk: rows_for(games, sport, mk, rb, None, fa, md.get("target", "line"))[0] for mk, md in live.items()}
    r_cache, w_cache, made = {}, {}, []
    for g in sorted(games, key=lambda g: g["start"]):
        tip = parse_t(g["start"])
        if g["start"][:10] < first_day or tip.date() > before.date() or (g.get("result") or {}).get("postponed"):
            continue
        cands = []
        for mk, md in live.items():
            k = f"{sport}|{g['id']}|{mk}"
            if k in bets:
                continue
            cp = lock_cp(md, sport)
            sl = lock_time(g, cp, oinfo)
            if sl >= before:
                continue                            # Cukey was live by then: its real decision stands
            si, sd = sl.isoformat(timespec="minutes"), sl.strftime("%Y-%m-%d")
            if si not in r_cache:
                r_cache[si] = R.build(games, sport, known_before=sl)
            if (mk, sd) not in w_cache:
                tr = [r for r in rows[mk] if r["date"] < sd]
                w_cache[(mk, sd)] = [float(v) for v in fit(tr)] if len({r["g"]["id"] for r in tr}) >= C.MIN_TRAIN_GAMES else None
            if not w_cache[(mk, sd)]:
                continue
            g_then = dict(g, inj=[x for x in (g.get("inj") or []) if x[0] <= si])
            p = predict_at(g_then, sport, mk, dict(md, weights=w_cache[(mk, sd)]), r_cache[si].get(g["id"]), cp, fa(sd))
            checked[k] = si
            if not p or abs(p["pred"]) < threshold(sport, mk, md.get("target", "line")) or p["exp_clv"] < C.SIGNAL_MIN_EXP_CLV or guard(sport, mk, md, p):
                continue
            cands.append((mk, md, cp, sl, p))
        keep = []
        for mk, md, cp, sl, p in sorted(cands, key=lambda c: (reliability(c[1]), c[4]["exp_clv"]), reverse=True):
            o = PAIR.get(mk)
            if o and (any(c[0] == o and c[4]["side"] == p["side"] for c in keep)
                      or (bets.get(f"{sport}|{g['id']}|{o}") or {}).get("side") == p["side"]):
                continue
            keep.append((mk, md, cp, sl, p))
        for mk, md, cp, sl, p in keep:
            k = f"{sport}|{g['id']}|{mk}"
            bets[k] = dict(key=k, sport=sport, gid=g["id"], mkt=mk, cp=cp, slot=sl.isoformat(timespec="minutes"), locked_at=sl.isoformat(timespec="minutes"),
                           side=p["side"], line=p["line"], price=p["price"], cur=p["cur"], pred=p["pred"], edge=p["exp_clv"],
                           start=g["start"], date=tip.strftime("%Y-%m-%d"), game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                           away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"),
                           tv=g.get("tv"), units=C.UNIT, clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None,
                           graded_at=None, rebuilt=f"{'DraftKings opener' if cp == 'open' else 'reading'} at its lock time, "
                                                   f"with only what was known then (before Cukey went live)")
            made.append(k)
    return made


def dedupe(bets, models):
    """Pending bets only: if a team has both a spread and a moneyline bet, keep the one from the more reliable model
    (then the bigger edge). Its look stays used up, so the dropped one never re-locks. Returns the keys dropped."""
    drop = []
    for k, b in list(bets.items()):
        if b["mkt"] != "spread" or b["result"] != "pending":
            continue
        o = next((x for x in bets.values() if x["sport"] == b["sport"] and x["gid"] == b["gid"] and x["mkt"] == "ml"
                  and x["side"] == b["side"] and x["result"] == "pending"), None)
        if not o:
            continue
        ms = (models.get(b["sport"]) or {})
        rs = (reliability(ms.get("spread")), b.get("edge") or 0)
        ro = (reliability(ms.get("ml")), o.get("edge") or 0)
        loser = o if rs >= ro else b
        drop.append(loser["key"])
        bets.pop(loser["key"], None)
    return drop


def update(bets, games_by_id, now):
    for b in bets.values():
        g = games_by_id.get((b["sport"], b["gid"]))
        if not g:
            continue
        if g.get("tv") and not b.get("tv"):
            b["tv"] = g["tv"]
        cl = norm(b["mkt"], (g.get("close") or {}).get(b["mkt"]))
        if cl and not b["close_final"]:
            c = clv_of(b["mkt"], b["sport"], b["side"], b["cur"], cl)
            cp_ = cl[2] if b["side"] in ("away", "under") else cl[1]
            b.update(clv=round(c, 4) if c is not None else None, close=cl[0], close_price=cp_, close_final=True)
        elif not b["close_final"] and g.get("snaps"):
            cur = cur_of(g["snaps"][-1], b["mkt"])
            if cur:
                c = clv_of(b["mkt"], b["sport"], b["side"], b["cur"], cur)
                b["live_clv"] = round(c, 4) if c is not None else None
        r = g.get("result") or {}
        if b["result"] == "pending" and r.get("hs") is not None:
            hs, as_ = r["hs"], r["as"]
            if b["mkt"] == "ml":
                v = hs - as_
                win = (v > 0) if b["side"] == "home" else (v < 0)
                if v == 0 and C.SPORTS[b["sport"]].get("soccer"):
                    v = -1                          # 3-way moneyline: a draw loses both team bets
            else:
                v = (hs - as_) + b["line"] if b["mkt"] == "spread" else (hs + as_) - b["line"]
                win = (v > 0) if b["side"] in ("home", "over") else (v < 0)
            res = "push" if v == 0 else "win" if win else "loss"
            b.update(result=res, profit=round(b["units"] * (am_dec(b["price"]) - 1), 4) if res == "win" else (-b["units"] if res == "loss" else 0.0),
                     final=f"{g['away']['abbr']} {as_:g} - {g['home']['abbr']} {hs:g}", graded_at=now.isoformat(timespec="minutes"))
        elif b["result"] == "pending" and r.get("postponed"):
            b.update(result="void", profit=0.0, graded_at=now.isoformat(timespec="minutes"))


INTRA_RESET = None


def bet_day(now):
    d = now - timedelta(hours=C.DAY_RESET_HOUR)
    return d.strftime("%Y-%m-%d")


def record_intraday(bets, now):
    """Today's average CLV (live line before tip, the close after), one point per run, plus expected profit.
    Calendar day (midnight to midnight ET) and only games that start today: future games never count."""
    day = now.strftime("%Y-%m-%d")
    today = [b for b in bets.values() if b["date"] == day and b["result"] != "void"]
    path = os.path.join(INTRA, f"{day}.json")
    hist = [] if INTRA_RESET == day else load(path, [])
    if not today and hist:
        hist = []                                  # no bets on today's games: nothing to chart (clears leftovers)
        save(path, hist)
    elif INTRA_RESET == day:
        save(path, hist)
    vals = [(b["clv"] if b["close_final"] else b["live_clv"], b) for b in today]
    vals = [(c, b) for c, b in vals if c is not None]
    if vals:
        evs = [clv_ev(c, b["price"]) * b["units"] for c, b in vals]
        pt = dict(t=now.isoformat(timespec="minutes"), avg=round(sum(c for c, _ in vals) / len(vals), 4), n=len(vals),
                  final=sum(1 for _, b in vals if b["close_final"]), xp=round(sum(evs), 3))
        if not hist or hist[-1]["t"] != pt["t"]:
            hist.append(pt)
            save(path, hist)
    return {"date": day, "points": hist}


def load_all():
    return load(PATH, {}), load(CHECKED, {})


def load_skips():
    return load(SKIPS, {})


def save_skips(skips):
    save(SKIPS, skips)


def save_all(bets, checked):
    save(PATH, bets)
    save(CHECKED, checked)
