"""Women's college basketball on Bet Slip: tracked from Dec 16, LIVE from Dec 23 (spreads and totals).

The same engine as NCAAB (slip.py), loaded a second time as its own module so it keeps its own state: ratings,
market ratings, daily walk-forward refit, the price-adjusted gap and the gap sizing. Since Dec 23 its bets are real (Plays, Results,
alerts), and every bet it tracked before that moved to Results as if it had been live. From the first run on, each game is judged once, at its opening line, the first time we see one (a line
that has already moved off its opener is skipped, as on NCAAB). Bets are graded like any other, and the page shows
them on the NCAAW model cards (Models tab) and the team ratings (Ratings tab). Nothing historical is added.

Data: NCAAW isn't one of Cukey's own sports (config.ORDER), so its scores and lines are recorded here each run; the
first run fills the gap since the last stored game."""
import importlib.util
import os
import traceback
from datetime import date, timedelta

from . import config as C
from .util import load, parse_t, save

SPW = "ncaaw"
DIR = os.path.join(C.DATA, "slip_w")
FILL_FROM = date(2026, 12, 6)


def _engine():
    spec = importlib.util.spec_from_file_location("vault._slip_w_engine", os.path.join(os.path.dirname(__file__), "slip.py"))
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    E.SP = SPW
    E.DIR = DIR
    E.P_BETS, E.P_DEC, E.P_MODEL, E.P_HIST, E.P_TIME, E.P_STATE = (os.path.join(DIR, f) for f in
        ("bets.json", "decided.json", "model.json", "history.json", "timing.json", "state.json"))
    E.P_INTRA = os.path.join(DIR, "intraday")
    E.LIVE = {(SPW, "spread"), (SPW, "total")}         # live since Dec 23
    E.LIVE_GROUPS = [(SPW, "spread"), (SPW, "total")]
    E.FROM_CUKEY = []
    return E


def record(store, now, state):
    """Scores and lines for NCAAW (first run: back to FILL_FROM)."""
    from . import record as R
    if not state.get("fill_v1"):
        from .backfill import backfill
        try:
            state["fill_v1"] = dict(at=now.isoformat(timespec="minutes"), n=list(backfill(SPW, store, now.date(), FILL_FROM)))
        except Exception:
            traceback.print_exc()
        store.flush()
    out = R.update_sport(store, SPW, now)
    store.flush()
    return out


def lock(E, games, pre, w, bets, decided, now):
    """Each game once, at its opening line: the bet the model would make there (tracking)."""
    from .bets import bet_key, off_opener
    from .reversed_lines import untrusted
    from .model import cur_of
    from .util import am_prob
    stamp = now.isoformat(timespec="minutes")
    made = []
    for g in games:
        r = pre.get(g["id"])
        if not r or g.get("state") != "pre" or parse_t(g["start"]) <= now or not g.get("espn_open"):
            continue
        fr = None
        for mk in ("spread", "total"):
            k = E._key(g, mk)
            if k in decided:
                continue
            o = (g.get("espn_open") or {}).get(mk)
            if not o or o[0] is None:
                continue
            cur = (cur_of(g["snaps"][-1], mk) if g.get("snaps") else None) or o
            if not E.eligible(mk, r):
                decided[k] = dict(at=stamp, why="not eligible")
                continue
            fr = fr or E.fair(w, g, r, r.get("absent") or [0.0, 0.0], adj=False)
            side, gap = E.pick(mk, fr, cur)
            price = cur[1] if side in ("home", "over") else cur[2]
            if am_prob(price) is None:
                continue
            moved = off_opener(g, mk, side, cur)
            if not moved and mk == "spread":
                moved = untrusted(g, r, cur[0])        # the line may be listed for the wrong team
            eg = E.egap(mk, gap, price)
            decided[k] = dict(at=stamp, side=side, gap=round(gap, 2), egap=round(eg, 2), moved=moved)
            if moved or eg < E.RULES[mk]["min_gap"] or gap > E.MAX_GAP[mk] or (mk == "spread" and abs(cur[0]) >= E.MAX_SPREAD_LINE):
                continue
            tip = parse_t(g["start"])
            bk = bet_key(SPW, g["id"], mk, side)
            bets[bk] = dict(key=bk, sport=SPW, gid=g["id"], mkt=mk, slot=stamp, locked_at=stamp, lock_rule="opener",
                            side=side, line=cur[0], price=price, cur=list(cur), gap=round(gap, 1), egap=round(eg, 2),
                            fair=round(-fr["margin"], 1) if mk == "spread" else round(fr["total"], 1),
                            start=g["start"], date=tip.strftime("%Y-%m-%d"),
                            game=f"{g['away']['abbr']} @ {g['home']['abbr']}", away=g["away"]["abbr"], home=g["home"]["abbr"],
                            away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"), tv=g.get("tv"),
                            units=E.units_of(mk, eg) * E.UNIT, track=False,
                            clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
            made.append(bets[bk])
    return made


def run(store, now):
    """Record NCAAW, refit daily, lock at openers (tracking), grade, and add NCAAW to docs/slip.json."""
    import numpy as np
    E = _engine()
    os.makedirs(DIR, exist_ok=True)
    state = load(E.P_STATE, {})
    state.setdefault("live_from", now.isoformat(timespec="minutes"))
    rec = record(store, now, state)
    games = store.all(SPW)
    pre, table, meta = E.SR.build(games)
    today = now.strftime("%Y-%m-%d")
    mdl = load(E.P_MODEL, {})
    refit = mdl.get("date") != today or not mdl.get("w") or mdl.get("v") != E.MODEL_V
    E.SM.attach(games, pre, None)
    if refit:
        E.TBIAS["v"] = 0.0
        w, sd, picks = E.backtest(games, pre)
        models = {mk: E.summarize(picks, mk) for mk in ("spread", "total")}
        mdl = dict(date=today, v=E.MODEL_V, w={k: [round(float(x), 5) for x in v] for k, v in w.items()}, sd=sd, models=models, meta=meta)
        w = {k: np.array(v) for k, v in mdl["w"].items()}
        mdl["tbias"] = E.total_bias(games, pre, w, now)
        save(E.P_MODEL, mdl)
    w = {k: np.array(v) for k, v in mdl["w"].items()}
    E.TBIAS["v"] = mdl.get("tbias", 0.0)
    bets, decided = load(E.P_BETS, {}), load(E.P_DEC, {})
    if not state.get("live_v1"):                   # Dec 23: NCAAW goes live; everything it tracked joins Results
        for b in bets.values():
            b["track"] = False
        state["live_v1"] = now.isoformat(timespec="minutes")
    if not state.get("scale10_v1"):                # Dec 28: the 1u-10u scale, past bets included
        E.resize(bets)
        state["scale10_v1"] = now.isoformat(timespec="minutes")
    new = lock(E, games, pre, w, bets, decided, now)
    made = len(new)
    E.grade(bets, {g["id"]: g for g in games}, now)
    save(E.P_BETS, bets)
    save(E.P_DEC, decided)
    state.update(last=now.isoformat(timespec="minutes"), record=rec, locked=made)
    save(E.P_STATE, state)
    lm, lh = E.live_models(list(bets.values()), {(SPW, g["id"]): g for g in games}, now, None)
    ms = lm.get(SPW, {})
    for mk, m in ms.items():                       # the walk-forward test's CLV by gap, for reference on the card
        m.update(tracking=False, test=dict(clv=mdl["models"][mk].get("clv"), n=mdl["models"][mk].get("clv_n"),
                                          gaps=mdl["models"][mk].get("gaps"), seasons=mdl["models"][mk].get("seasons")))
    out = load(E.OUT, {})                          # docs/slip.json, written by the NCAAB engine just before this
    if not out:
        return dict(record=rec, locked=made, new=new)
    if not any(s.get("key") == SPW for s in out.get("sports") or []):
        out.setdefault("sports", []).append(dict(key=SPW, label="NCAAW", spread=True))
    out.setdefault("models", {})[SPW] = ms
    out["history"] = [h for h in out.get("history") or [] if h.get("sport") != SPW] + lh
    live_w = [b for b in bets.values() if not b.get("track")]
    out["bets"] = sorted([b for b in out.get("bets") or [] if b.get("sport") != SPW] + live_w, key=lambda b: (b["date"], b["start"], b["key"]))
    out["tracking"] = [b for b in out.get("tracking") or [] if b.get("sport") != SPW] + \
        sorted([b for b in bets.values() if b.get("track")], key=lambda b: (b["date"], b["start"], b["key"]), reverse=True)
    out["live_markets"] = sorted(set(out.get("live_markets") or []) | {f"{SPW}|spread", f"{SPW}|total"})
    try:                                           # Today's CLV: every live bet, NCAAB and NCAAW together
        out["clv_today"] = E.intraday({b["key"]: b for b in out["bets"]}, now)
    except Exception:
        traceback.print_exc()
    out.setdefault("teams", {})[SPW] = table[:400]
    out.setdefault("leagues", {})[SPW] = meta
    save(E.OUT, out)
    return dict(record=rec, locked=made, bets=len(bets), new=new)
