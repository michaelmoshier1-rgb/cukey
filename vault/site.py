"""docs/data.json for the page."""
import os
from datetime import timedelta

from . import config as C
from . import opens as OP
from .bets import lock_cp, lock_time, open_state, ready, slot_of
from . import fair as F, news
from .model import FEATURES, predict_live
from .util import parse_t, save


def _cur(g):
    s = (g.get("snaps") or [None])[-1]
    if not s:
        return None
    return dict(spread=[s[1], s[2], s[3]] if s[1] is not None else None, total=[s[4], s[5], s[6]] if s[4] is not None else None,
                ml=[s[7], s[8]] if s[7] is not None else None, t=s[0])


def coverage(games):
    lines = [g for g in games if g.get("espn_open") or g.get("snaps")]
    closed = [g for g in games if g.get("close")]
    graded = [g for g in games if g.get("grades")]
    sp = [g for g in graded if g["grades"].get("spread") in ("home", "away")]
    fav_cov = [((g["close"]["spread"][0] < 0) == (g["grades"]["spread"] == "home")) for g in sp if g["close"].get("spread") and g["close"]["spread"][0] != 0]
    home_cov = [g["grades"]["spread"] == "home" for g in sp]
    tot = [g["grades"]["total"] == "over" for g in graded if g["grades"].get("total") in ("over", "under")]
    moves = []
    for g in closed:
        o, c = (g.get("espn_open") or {}).get("spread"), g["close"].get("spread")
        if o and c and o[0] is not None and c[0] is not None:
            moves.append(abs(c[0] - o[0]))
    pct = lambda v: round(sum(v) / len(v), 4) if v else None
    return dict(games=len(games), with_lines=len(lines), readings=sum(len(g.get("snaps", [])) for g in games),
                tracked=sum(1 for g in games if g.get("snaps")), closed=len(closed), graded=len(graded),
                since=min((g["start"][:10] for g in games), default=None), fav_cover=pct(fav_cov), home_cover=pct(home_cov),
                over=pct(tot), avg_spread_move=round(sum(moves) / len(moves), 2) if moves else None, n_ats=len(sp), n_tot=len(tot))


def build(now, allg, ratings, models, history, sig, report, bets=None, clv_today=None, fairs=None, tables=None, oinfo=None, skips=None):
    oinfo = oinfo or {sp: OP.DEFAULT[sp] for sp in C.ORDER}
    fairs, tables = fairs or {}, tables or {}
    t0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    out = dict(updated=now.isoformat(timespec="seconds"), sports=[dict(key=s, label=C.SPORTS[s]["label"], spread=C.SPORTS[s]["spread"]) for s in C.ORDER],
               features={mk: [dict(key=k, name=n, desc=d) for k, n, d in fs] for mk, fs in FEATURES.items()},
               fair_features=dict(spread=[dict(key=k, name=n, desc=d) for k, n, d in F.S_FEAT], total=[dict(key=k, name=n, desc=d) for k, n, d in F.T_FEAT]),
               fair=fairs, teams={sp: (tables.get(sp) or [])[:400] for sp in C.ORDER}, checkpoints=[str(c) for c in C.CHECKPOINTS],
               min_train=C.MIN_TRAIN_GAMES, report=report, coverage={}, lines={}, models=models, history=history[-1500:])
    # every rated team / player (no 400 cap): Elo and games played, for SplashMikey's +Median league medians
    out["elo_all"] = {sp: {str(t["id"]): [t.get("elo"), t.get("games")] for t in (tables.get(sp) or []) if t.get("elo") is not None} for sp in C.ORDER}
    for sp in C.ORDER:
        games = allg[sp]
        out["coverage"][sp] = coverage(games)
        rows = []
        horizon = now + timedelta(days=(C.SPORTS[sp]["ahead"] if sp in ("nfl", "ncaaf") else 2) + 1)
        for g in sorted(games, key=lambda g: g["start"]):
            st = parse_t(g["start"])
            if st < t0 or st > horizon:
                continue
            rt = ratings[sp].get(g["id"]) or {}
            preds = {}
            for mk, md in (models.get(sp) or {}).items():
                if isinstance(md, dict) and md.get("status") != "Learning":
                    p = predict_live(g, sp, mk, md, rt, now, fairs.get(sp)) if g.get("state") == "pre" else None
                    if p:
                        preds[mk] = dict(pred=p["pred"], side=p["side"], exp_clv=p["exp_clv"], cp=p["cp"])
            rows.append(dict(id=g["id"], start=g["start"], state=g.get("state"), detail=g.get("detail"),
                             away=dict(abbr=g["away"]["abbr"], logo=g["away"].get("logo")), home=dict(abbr=g["home"]["abbr"], logo=g["home"].get("logo")),
                             open=g.get("espn_open"), cur=_cur(g), close=g.get("close"), result=g.get("result"), grades=g.get("grades"),
                             hist=[[s[0], s[1], s[4]] for s in g.get("snaps", [])], rating=rt or None, preds=preds,
                             fair=F.card(fairs.get(sp), sp, g, rt, news.inj_at(g) if g.get("inj") else None) if rt.get("line") is not None else None,
                             inj=g.get("inj_list"), weather=g.get("weather")))
        out["lines"][sp] = rows
    cutoff = (now - timedelta(days=30)).isoformat()
    out["signals"] = sorted([s for s in sig.values() if s["at"] >= cutoff], key=lambda s: s["at"], reverse=True)
    allsig = [s for s in sig.values() if s.get("clv") is not None]
    out["signal_summary"] = dict(n=len(sig), closed=len(allsig),
                                 clv=round(sum(s["clv"] for s in allsig) / len(allsig), 4) if allsig else None)
    bets = bets or {}
    out["bets"] = sorted(bets.values(), key=lambda b: (b["date"], b["start"], b["key"]))
    out["clv_today"] = clv_today or {}
    out["day_reset_hour"] = C.DAY_RESET_HOUR
    out["unit"] = C.UNIT
    # lock schedule: when each sport/market's upcoming games will be checked
    # lock schedule for every market, each at its own measured sweet spot (moves as the model learns).
    # at-open markets get the clock time that sport's lines are usually up. live = a proven market will actually bet
    planned, locks = {}, {}
    for sp in C.ORDER:
        oi = oinfo.get(sp) or OP.DEFAULT[sp]
        for mk, md in (models.get(sp) or {}).items():
            if not isinstance(md, dict) or "status" not in md:
                continue
            cp = lock_cp(md)
            live = ready(md) and sp not in C.HOLD_SPORTS
            locks.setdefault(sp, {})[mk] = dict(cp=cp, live=live, status=md.get("status"),
                                                when=("lines open ~" + OP.describe(oi)) if cp == "open" else (f"{cp[1:]}h after lines open (~{OP.describe(oi)})" if isinstance(cp, str) else f"{cp}h before tip"))
            for g in allg[sp]:
                if g.get("state") != "pre" or parse_t(g["start"]) <= now:
                    continue
                st = lock_time(g, cp, oi)
                if cp == "open" and open_state(g, st, now) == "missed":
                    continue
                if st <= now - timedelta(minutes=15):
                    continue
                k = st.isoformat(timespec="minutes")
                e = planned.setdefault(k, {"slot": k, "sports": {}, "live_sports": [], "games": set(), "live": False})
                e["sports"][sp] = e["sports"].get(sp, 0) + 1
                e["games"].add((sp, g["id"]))
                if live:
                    e["live"] = True
                    if sp not in e["live_sports"]:
                        e["live_sports"].append(sp)
    for e in planned.values():
        e["games"] = len(e["games"])
    sk = list((skips or {}).values())
    out["skips"] = sorted([s for s in sk if s["at"] >= cutoff], key=lambda s: s["at"], reverse=True)[:200]
    summ = {}
    for s in sk:
        e = summ.setdefault(f"{s['sport']}|{s['mkt']}", dict(n=0, clv=[], units=0.0, graded=0))
        e["n"] += 1
        if s.get("clv") is not None and s.get("close_final"):
            e["clv"].append(s["clv"])
        if s["result"] in ("win", "loss", "push"):
            e["graded"] += 1
            e["units"] += s.get("profit") or 0
    out["skip_summary"] = {k: dict(n=v["n"], graded=v["graded"], units=round(v["units"], 2),
                                   clv=round(sum(v["clv"]) / len(v["clv"]), 4) if v["clv"] else None) for k, v in summ.items()}
    out["hold"] = dict(C.HOLD_SPORTS)
    if C.BET_ONLY is not None:                     # only these markets bet; everything else shows as not active
        for sp_, mks in (out.get("models") or {}).items():
            for mk_, md_ in (mks or {}).items():
                if isinstance(md_, dict):
                    md_["bets_off"] = (sp_, mk_) not in C.BET_ONLY
    out["guard"] = dict(hard=C.HARD_MAX_EXP_CLV, max=C.DEFAULT_MAX_EXP_CLV, gap_sd=C.DEFAULT_GAP_SD, gap_ml=C.DEFAULT_GAP_ML,
                        min_calls=C.CAP_MIN_CALLS, max_cut=C.CAP_MAX_CUT, steam_min=C.STEAM_WINDOW_MIN, steam=C.STEAM_MOVE,
                        sd={sp: [C.SPORTS[sp]["sd"], C.SPORTS[sp]["sd_tot"]] for sp in C.ORDER})
    out["opens"] = {sp: dict(oinfo.get(sp) or OP.DEFAULT[sp], text=OP.describe(oinfo.get(sp) or OP.DEFAULT[sp])) for sp in C.ORDER}
    out["planned"] = sorted(planned.values(), key=lambda e: e["slot"])
    out["locks"] = locks
    save(os.path.join(C.DOCS, "data.json"), out)
    # every team's / player's Elo (not just the top 400 kept above), for SplashMikey's Elo tab and matchup rows
    save(os.path.join(C.DOCS, "elo.json"), {sp: [[r.get("abbr") or "", r.get("name") or "", r.get("logo") or "", int(r["elo"]), r.get("games") or 0]
                                                 for r in (tables.get(sp) or []) if r.get("elo") is not None] for sp in C.ORDER})
