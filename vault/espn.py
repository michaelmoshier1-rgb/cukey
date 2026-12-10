"""ESPN scoreboard + summary: games, scores and DraftKings lines (open and current)."""
import json, time, urllib.parse, urllib.request
from datetime import timedelta

from . import config as C
from .util import num, parse_t

UA = {"User-Agent": "Mozilla/5.0 (cukey)"}


def get(url, tries=3):
    err = ""
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            err = str(e)
            time.sleep(1.5 * (i + 1))
    raise IOError(err)


FETCH = get   # swapped out in tests


def dget(o, *path):
    for p in path:
        if isinstance(o, list):
            o = o[p] if isinstance(p, int) and len(o) > p else None
        elif isinstance(o, dict):
            o = o.get(p)
        else:
            return None
    return o


def _line(x):
    s = str(x if x is not None else "").strip().lower().lstrip("ou")
    if s in ("pk", "pick", "even", "ev"):
        return 0.0
    try:
        return float(s.replace("+", ""))
    except Exception:
        return None


def fix_spread_sign(sp, ml):
    """ESPN occasionally reports a spread with the sign flipped (e.g. a -425 moneyline favorite listed at +11.5).
    When the moneyline clearly names the favorite (12+ points of win %) and the spread disagrees by 2.5+, flip it."""
    if not sp or not ml or sp[0] is None or ml[0] is None or ml[1] is None:
        return sp
    p = lambda o: -o / (-o + 100) if o < 0 else 100 / (o + 100)
    ph = p(ml[0]) / (p(ml[0]) + p(ml[1]))
    if abs(ph - 0.5) >= 0.12 and abs(sp[0]) >= 2.5 and ((sp[0] < 0) != (ph > 0.5)):
        return [-sp[0]] + list(sp[1:])
    return sp


def odds_full(lst):
    """DraftKings spread / total / moneyline from an ESPN odds or pickcenter list:
    {"spread": {"open": [home_line, home_price, away_price], "cur": [...]}, "total": {..[line, over, under]}, "ml": {..[home, away]}}"""
    if not lst:
        return None
    o = next((x for x in lst if any(b in str(dget(x, "provider", "name") or "").lower() for b in C.BOOK_PREF)), lst[0])
    out = {"book": dget(o, "provider", "name")}

    def pair(which):
        l = _line(dget(o, "pointSpread", "home", which, "line"))
        if l is None:
            al = _line(dget(o, "pointSpread", "away", which, "line"))
            l = -al if al is not None else None
        if l is None:
            return None
        return [l, num(dget(o, "pointSpread", "home", which, "odds")) or -110, num(dget(o, "pointSpread", "away", which, "odds")) or -110]
    so, sc = pair("open"), pair("close")
    if sc is None and o.get("spread") is not None and o.get("details"):
        det = str(o["details"]).split()
        v = _line(det[-1]) if det else None
        home_ab = str(dget(o, "homeTeamOdds", "team", "abbreviation") or "").upper()
        if v is not None:
            sc = [v if det[0].upper() == home_ab else -v,
                  num(dget(o, "homeTeamOdds", "spreadOdds")) or -110, num(dget(o, "awayTeamOdds", "spreadOdds")) or -110]
    if so or sc:
        out["spread"] = dict(open=so or sc, cur=sc or so)

    def tot(which):
        t = _line(dget(o, "total", "over", which, "line"))
        if t is None:
            return None
        return [t, num(dget(o, "total", "over", which, "odds")) or -110, num(dget(o, "total", "under", which, "odds")) or -110]
    to_, tc = tot("open"), tot("close")
    if tc is None and num(o.get("overUnder")):
        tc = [num(o.get("overUnder")), num(o.get("overOdds")) or -110, num(o.get("underOdds")) or -110]
    if to_ or tc:
        out["total"] = dict(open=to_ or tc, cur=tc or to_)

    def ml(which):
        h, a = num(dget(o, "moneyline", "home", which, "odds")), num(dget(o, "moneyline", "away", which, "odds"))
        if which == "close" and (h is None or a is None):
            h = h if h is not None else num(dget(o, "homeTeamOdds", "moneyLine"))
            a = a if a is not None else num(dget(o, "awayTeamOdds", "moneyLine"))
        if not (h and a):
            return None
        d = num(dget(o, "drawOdds", "moneyLine")) if which == "close" else num(dget(o, "moneyline", "draw", "open", "odds"))
        return [h, a, d] if d else [h, a]          # soccer: 3-way with the draw
    mo, mc = ml("open"), ml("close")
    if mo or mc:
        out["ml"] = dict(open=mo or mc, cur=mc or mo)
    if "spread" in out and "ml" in out:
        out["spread"] = dict(open=fix_spread_sign(out["spread"]["open"], out["ml"]["open"]),
                             cur=fix_spread_sign(out["spread"]["cur"], out["ml"]["cur"]))
    return out if len(out) > 1 else None


def team(c):
    t = c.get("team") or {}
    return dict(id=str(t.get("id") or c.get("id") or ""), abbr=(t.get("abbreviation") or "").upper(),
                name=t.get("displayName") or "", short=t.get("shortDisplayName") or t.get("location") or "",
                logo=t.get("logo") or "")


def parse_event(ev):
    st_type = dget(ev, "season", "type")
    if st_type in (1, 4):                           # preseason / off-season (US leagues); soccer uses its own big type ids
        return None
    comp = (ev.get("competitions") or [{}])[0]
    cs = comp.get("competitors") or []
    H = next((c for c in cs if c.get("homeAway") == "home"), None)
    A = next((c for c in cs if c.get("homeAway") == "away"), None)
    if not H or not A:
        return None
    st = (comp.get("status") or ev.get("status") or {}).get("type") or {}
    name = str(st.get("name") or "")
    state = "final" if st.get("completed") else ("off" if ("POSTPONED" in name or "CANCEL" in name)
                                                 else ("live" if st.get("state") == "in" else "pre"))
    tv = None
    for b in comp.get("broadcasts") or []:
        if b.get("names"):
            tv = b["names"][0]
            break
    if not tv:
        for b in comp.get("geoBroadcasts") or []:
            tv = dget(b, "media", "shortName")
            if tv:
                break
    return dict(tv=tv, id=str(ev["id"]), start=parse_t(ev["date"]).isoformat(timespec="minutes"),
                home=team(H), away=team(A), neutral=bool(comp.get("neutralSite")), state=state,
                detail=st.get("shortDetail") or "", hs=num(H.get("score")), as_=num(A.get("score")),
                odds=odds_full(comp.get("odds")))


def scoreboard(sport, d0, d1):
    """Every game from date d0 to d1 (inclusive), in chunks of the sport's `chunk` days (big slates stay under ESPN's cap)."""
    step = C.SPORTS[sport].get("chunk")
    if step and (d1 - d0).days >= step:
        out, a = [], d0
        while a <= d1:
            b = min(a + timedelta(days=step - 1), d1)
            out += _scoreboard(sport, a, b)
            a = b + timedelta(days=1)
        return out
    return _scoreboard(sport, d0, d1)


def _scoreboard(sport, d0, d1):
    cfg = C.SPORTS[sport]
    base = C.ESPN_SB.format(path=cfg["path"])
    q = dict(cfg["q"], dates=f"{d0:%Y%m%d}-{d1:%Y%m%d}")
    try:
        data = FETCH(base + "?" + urllib.parse.urlencode(q))
        evs = data.get("events") or []
        if evs or d0 == d1:
            return [g for g in (parse_event(e) for e in evs) if g]
    except Exception:
        pass
    out, d = [], d0
    while d <= d1:
        try:
            data = FETCH(base + "?" + urllib.parse.urlencode(dict(cfg["q"], dates=f"{d:%Y%m%d}")))
            out += [g for g in (parse_event(e) for e in data.get("events") or []) if g]
        except Exception:
            pass
        d += timedelta(days=1)
    return out


def summary_odds(sport, eid):
    """DraftKings open + close from a game's summary (pickcenter): used once a game is final."""
    try:
        sm = FETCH(C.ESPN_SUMMARY.format(path=C.SPORTS[sport]["path"], eid=eid))
    except Exception:
        return None
    return odds_full(sm.get("pickcenter"))


# ---------------- box scores, injuries, weather (free ESPN feeds) ----------------
ESPN_INJ = "https://site.api.espn.com/apis/site/v2/sports/{path}/injuries"


def summary(sport, eid):
    try:
        return FETCH(C.ESPN_SUMMARY.format(path=C.SPORTS[sport]["path"], eid=eid)) or {}
    except Exception:
        return {}


def _f(v):
    try:
        return float(str(v).replace(",", ""))
    except Exception:
        return None


def _mins(v):
    """'34' or '34:12' -> minutes."""
    s = str(v or "")
    if ":" in s:
        a, b = s.split(":", 1)
        return (_f(a) or 0) + (_f(b) or 0) / 60
    return _f(s)


def _pair(v):
    """'40-88' -> (40, 88)."""
    s = str(v or "")
    if "-" in s:
        a, b = s.split("-", 1)
        return _f(a), _f(b)
    return None, None


def parse_box(sport, sm):
    """Per team: efficiency inputs + who played. {team_id: {poss, ypp, plays, shots, players: {aid: value-used}, starters, qb, goalie}}"""
    out = {}
    for t in dget(sm, "boxscore", "teams") or []:
        tid = str(dget(t, "team", "id") or "")
        if not tid:
            continue
        st = {str(s.get("name") or ""): s.get("displayValue") for s in t.get("statistics") or []}
        d = {}
        if sport in ("nba", "ncaab", "ncaaw"):
            fga = fta = None
            for k, v in st.items():
                kl = k.lower()
                if kl.startswith("fieldgoalsmade") and "-" in str(v):
                    fga = _pair(v)[1]
                elif kl.startswith("freethrowsmade") and "-" in str(v):
                    fta = _pair(v)[1]
            orb = _f(st.get("offensiveRebounds"))
            to = _f(st.get("totalTurnovers") if st.get("totalTurnovers") is not None else st.get("turnovers"))
            if None not in (fga, fta, orb, to):
                d["poss"] = round(fga - orb + to + 0.475 * fta, 1)
        elif sport in ("nfl", "ncaaf"):
            yds, plays = _f(st.get("totalYards")), _f(st.get("totalOffensivePlays"))
            if yds is not None and plays:
                d["ypp"], d["plays"] = round(yds / plays, 3), plays
            elif _f(st.get("yardsPerPlay")) is not None:
                d["ypp"] = _f(st.get("yardsPerPlay"))
        elif sport == "nhl":
            sh = _f(st.get("shotsTotal") if st.get("shotsTotal") is not None else st.get("shots"))
            if sh is not None:
                d["shots"] = sh
        elif sport == "epl":                        # shots on target: the soccer efficiency stat
            sh = _f(st.get("shotsOnTarget") if st.get("shotsOnTarget") is not None else st.get("totalShots"))
            if sh is not None:
                d["shots"] = sh
        out[tid] = d
    for blk in dget(sm, "boxscore", "players") or []:
        tid = str(dget(blk, "team", "id") or "")
        if tid not in out:
            out[tid] = {}
        d = out[tid]
        pl = d.setdefault("players", {})
        for cat in blk.get("statistics") or []:
            keys = [str(k) for k in (cat.get("keys") or cat.get("names") or [])]
            cname = str(cat.get("name") or cat.get("type") or "").lower()
            for a in cat.get("athletes") or []:
                aid = str(dget(a, "athlete", "id") or "")
                if not aid:
                    continue
                vals = dict(zip(keys, a.get("stats") or []))
                if sport in ("nba", "ncaab", "ncaaw"):
                    m = _mins(vals.get("minutes") or vals.get("MIN"))
                    pl[aid] = round(m, 1) if m else 0.0
                elif sport in ("nfl", "ncaaf"):
                    if cname == "passing":
                        att = _pair(vals.get("completions/passingAttempts"))[1]
                        if att:
                            pl[aid] = att
                            if att >= (d.get("qb_att") or 0):
                                d["qb"], d["qb_att"] = aid, att
                elif sport == "nhl":
                    if "goal" in cname:
                        toi = _mins(vals.get("timeOnIce") or vals.get("TOI"))
                        if toi and toi >= (d.get("g_toi") or 0):
                            d["goalie"], d["g_toi"] = aid, toi
                    else:
                        toi = _mins(vals.get("timeOnIce") or vals.get("TOI"))
                        if toi:
                            pl[aid] = round(toi, 1)
    return out


def _athlete_id(a):
    """ESPN's injury feed dropped athlete.id: fall back to the id in the player's links or headshot."""
    if a.get("id"):
        return str(a["id"])
    import re
    for l in a.get("links") or []:
        m = re.search(r"/id/(\d+)", str(l.get("href") or ""))
        if m:
            return m.group(1)
    m = re.search(r"/players/full/(\d+)\.png", str(dget(a, "headshot", "href") or ""))
    return m.group(1) if m else ""


def _inj_list(rows):
    out = []
    for r in rows or []:
        a = r.get("athlete") or {}
        aid = _athlete_id(a)
        st = str(r.get("status") or dget(r, "type", "description") or dget(r, "fantasyStatus", "description") or "").strip()
        if aid and st:
            out.append(dict(id=aid, name=a.get("displayName") or a.get("shortName") or "", pos=dget(a, "position", "abbreviation") or "", status=st))
    return out


def injuries_from_summary(sm):
    out = {}
    for t in sm.get("injuries") or []:
        tid = str(dget(t, "team", "id") or "")
        if tid:
            out[tid] = _inj_list(t.get("injuries"))
    return out


def league_injuries(sport):
    """One call: every team's injury report (NFL/NBA/NHL; college feeds are spotty). {team_id: [{id, name, pos, status}]}"""
    try:
        data = FETCH(ESPN_INJ.format(path=C.SPORTS[sport]["path"]))
    except Exception:
        return None
    out = {}
    for t in data.get("injuries") or []:
        tid = str(t.get("id") or dget(t, "team", "id") or "")
        if tid:
            out[tid] = _inj_list(t.get("injuries"))
    return out or None


def weather(sm):
    gi = sm.get("gameInfo") or {}
    w = gi.get("weather") or {}
    indoor = dget(gi, "venue", "indoor")
    out = {}
    t = _f(w.get("temperature") if w.get("temperature") is not None else w.get("highTemperature"))
    if t is not None:
        out["temp"] = t
    for k in ("windSpeed", "wind", "gust"):
        if _f(w.get(k)) is not None:
            out["wind"] = _f(w.get(k))
            break
    if indoor is not None:
        out["indoor"] = bool(indoor)
    return out


# ---------------- ESPN's per-game odds feed: every sportsbook's open and close (also for past seasons) ----------------
ESPN_CORE_ODDS = "https://sports.core.api.espn.com/v2/sports/{a}/leagues/{b}/events/{eid}/competitions/{eid}/odds"
_SKIP_BOOKS = ("live", "accuscore", "numberfire", "teamrankings", "consensus")


def _cv(o, price=False):
    """A core-feed value: {"american": "-7.5", "value": ...} or a bare number -> float."""
    if o is None:
        return None
    if isinstance(o, (int, float)):
        return float(o)
    if isinstance(o, dict):
        for k in ("american", "alternateDisplayValue") + (() if price else ("value",)):
            v = o.get(k)
            if v is None:
                continue
            s = str(v).strip().upper()
            if s in ("EVEN", "EV"):
                return 100.0
            if s in ("PK", "PICK"):
                return 0.0
            try:
                return float(s.replace("+", "").lstrip("OU"))
            except Exception:
                continue
    return None


def _median(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def core_odds(sport, eid):
    """Market open + close from every sportsbook ESPN lists for a game (median across books), in the same shape as
    odds_full(). Used when the game summary has no DraftKings line. None if nothing usable."""
    a, b = C.SPORTS[sport]["path"].split("/", 1)
    try:
        data = FETCH(ESPN_CORE_ODDS.format(a=a, b=b, eid=eid))
    except Exception:
        return None
    books = [p for p in (data.get("items") or []) if not any(s in str(dget(p, "provider", "name") or "").lower() for s in _SKIP_BOOKS)]
    if not books:
        return None
    rows = {k: [] for k in ("so", "sc", "spo_h", "spo_a", "spc_h", "spc_a", "to", "tc", "tpo_o", "tpo_u", "tpc_o", "tpc_u", "mo_h", "mo_a", "mc_h", "mc_a", "md")}
    for p in books:
        H, A = p.get("homeTeamOdds") or {}, p.get("awayTeamOdds") or {}
        rows["so"].append(_cv(dget(H, "open", "pointSpread")))
        rows["sc"].append(_cv(dget(H, "close", "pointSpread")) if dget(H, "close", "pointSpread") is not None else num(p.get("spread")))
        rows["spo_h"].append(_cv(dget(H, "open", "spread"), True)); rows["spo_a"].append(_cv(dget(A, "open", "spread"), True))
        rows["spc_h"].append(_cv(dget(H, "close", "spread"), True) or num(H.get("spreadOdds")))
        rows["spc_a"].append(_cv(dget(A, "close", "spread"), True) or num(A.get("spreadOdds")))
        rows["to"].append(_cv(dget(p, "open", "total")))
        rows["tc"].append(_cv(dget(p, "close", "total")) if dget(p, "close", "total") is not None else num(p.get("overUnder")))
        rows["tpo_o"].append(_cv(dget(p, "open", "over"), True)); rows["tpo_u"].append(_cv(dget(p, "open", "under"), True))
        rows["tpc_o"].append(_cv(dget(p, "close", "over"), True) or num(p.get("overOdds")))
        rows["tpc_u"].append(_cv(dget(p, "close", "under"), True) or num(p.get("underOdds")))
        rows["mo_h"].append(_cv(dget(H, "open", "moneyLine"), True)); rows["mo_a"].append(_cv(dget(A, "open", "moneyLine"), True))
        rows["mc_h"].append(_cv(dget(H, "close", "moneyLine"), True) or num(H.get("moneyLine")))
        rows["mc_a"].append(_cv(dget(A, "close", "moneyLine"), True) or num(A.get("moneyLine")))
        rows["md"].append(num(dget(p, "drawOdds", "moneyLine")))
    md = {k: _median(v) for k, v in rows.items()}
    half = lambda x: None if x is None else round(x * 2) / 2
    pr = lambda x: -110.0 if x is None or abs(x) < 100 else float(round(x))
    out = {"book": f"market median ({len(books)} books)"}
    ok = lambda x: x is not None and abs(x) >= 100
    mlo = [float(round(md["mo_h"])), float(round(md["mo_a"]))] if ok(md["mo_h"]) and ok(md["mo_a"]) else None
    mlc = [float(round(md["mc_h"])), float(round(md["mc_a"]))] if ok(md["mc_h"]) and ok(md["mc_a"]) else None
    if md["sc"] is not None or md["so"] is not None:
        sc = [half(md["sc"] if md["sc"] is not None else md["so"]), pr(md["spc_h"]), pr(md["spc_a"])]
        so = [half(md["so"]), pr(md["spo_h"]), pr(md["spo_a"])] if md["so"] is not None else sc
        out["spread"] = dict(open=fix_spread_sign(so, mlo or mlc), cur=fix_spread_sign(sc, mlc))
    if md["tc"] is not None or md["to"] is not None:
        tc = [half(md["tc"] if md["tc"] is not None else md["to"]), pr(md["tpc_o"]), pr(md["tpc_u"])]
        to = [half(md["to"]), pr(md["tpo_o"]), pr(md["tpo_u"])] if md["to"] is not None else tc
        out["total"] = dict(open=to, cur=tc)
    if (mlo or mlc) and ok(md["md"]):            # soccer: add the draw (one price; ESPN keeps no draw opener)
        mlo, mlc = (mlo + [float(round(md["md"]))]) if mlo else None, (mlc + [float(round(md["md"]))]) if mlc else None
    if mlo or mlc:
        out["ml"] = dict(open=mlo or mlc, cur=mlc or mlo)
    return out if len(out) > 1 else None
