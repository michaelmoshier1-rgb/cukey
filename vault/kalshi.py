"""ATP and WTA match-winner prices from Kalshi (public market data, no key), stored like every other game.

Kalshi lists each match as an event with one YES/NO market per player ("Alcaraz wins"). Cukey reads each player's
YES ask (the price you'd pay) every 15 minutes and stores it as an American moneyline, so tennis sits in the same
format as everything else: 0.62 -> -163, 0.40 -> +150. Prices are before Kalshi's trading fee.

A match record matches the team-sport layout:
  home = the first player in Kalshi's listing, away = the other (always neutral), start = Kalshi's scheduled time
  snaps [t, None x6, ml_home, ml_away]   close = last reading before the scheduled start   result {hs, as} = 1/0
Backfill: every settled match Kalshi has listed, with hourly prices from open to start (Kalshi candlesticks)."""
import json, os, sys, time, urllib.parse
from datetime import datetime, timedelta, timezone

from . import config as C
from .espn import get
from .store import Store, grade
from .util import ET, now_et, parse_t

API = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = {"atp": "KXATPMATCH", "wta": "KXWTAMATCH", "atpc": "KXATPCHALLENGERMATCH", "wtac": "KXWTACHALLENGERMATCH"}
NO_ESPN = {"atpc", "wtac"}   # ESPN doesn't cover Challengers / WTA 125: start times come from the prices (trim_starts)
PAUSE = 0.07          # stay well under Kalshi's public rate limit
MAX_OVERROUND = 1.06  # both players' asks must add up to 106% or less: a real two-sided market, not an empty book
CLOSE_BEFORE_MIN = 30 # the close is the last reading at least this long before the scheduled start (no in-play prices)
MAX_OVERROUND_SPORT = {"atpc": 1.08, "wtac": 1.08}   # thinner books one level down: allow a slightly wider spread


def _mx(sport):
    return MAX_OVERROUND_SPORT.get(sport, MAX_OVERROUND)


def p2am(p):
    """Price in dollars (implied probability) -> American odds, rounded like a sportsbook."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return None
    if not 0.005 < p < 0.995:
        return None
    return float(round(-100 * p / (1 - p))) if p >= 0.5 else float(round(100 * (1 - p) / p))


def _get(path, **q):
    q = {k: v for k, v in q.items() if v is not None}
    time.sleep(PAUSE)
    return get(f"{API}{path}?{urllib.parse.urlencode(q)}")


def _pages(path, **q):
    cur = None
    while True:
        d = _get(path, limit=1000, cursor=cur, **q)
        for m in d.get("markets") or []:
            yield m
        cur = d.get("cursor")
        if not cur:
            return


def _iso(s):
    return parse_t(s).isoformat(timespec="minutes") if s else None


def _player(m):
    name = (m.get("yes_sub_title") or m.get("title") or "").replace(" wins", "").strip()
    code = m["ticker"].rsplit("-", 1)[-1]
    last = name.split()[-1] if name else code
    pid = ((m.get("custom_strike") or {}).get("tennis_competitor")) or code
    return dict(id=str(pid), abbr=last[:12], name=name, short=last, logo=None)


def _pairs(markets):
    ev = {}
    for m in markets:
        ev.setdefault(m["event_ticker"], []).append(m)
    for et, ms in ev.items():
        if len(ms) == 2:
            yield et, sorted(ms, key=lambda m: m["ticker"])


def _liquid(pa, pb, mx=MAX_OVERROUND):
    """Both asks present and the book tight enough to be a real price (newly listed markets often show 93c/93c)."""
    try:
        pa, pb = float(pa), float(pb)
    except (TypeError, ValueError):
        return False
    return 0.005 < pa < 0.995 and 0.005 < pb < 0.995 and pa + pb <= mx


def _row(pa, pb, mx=MAX_OVERROUND):
    return [None, None, None, None, None, None, p2am(pa), p2am(pb)] if _liquid(pa, pb, mx) else None


def _reading(a, b, mx=MAX_OVERROUND):
    """[None x6, ml_a, ml_b] from each player's YES ask, or None if the market isn't a real two-sided price yet."""
    return _row(a.get("yes_ask_dollars"), b.get("yes_ask_dollars"), mx)


def _am2p(x):
    return -x / (-x + 100) if x < 0 else 100 / (x + 100)


def clean(rec):
    """Drop stored readings that weren't a real market (empty book) or came too close to the start; reset the
    open/close/grade from what's left. Returns True if anything changed."""
    s = rec.get("snaps") or []
    cut = (parse_t(rec["start"]) - timedelta(minutes=CLOSE_BEFORE_MIN)).isoformat(timespec="minutes")
    keep = [x for x in s if x[7] is not None and x[8] is not None and _am2p(x[7]) + _am2p(x[8]) <= _mx(rec.get("sport")) + 0.005
            and (x[0] <= cut or rec.get("state") == "pre")]
    if keep == s:
        return False
    rec["snaps"] = keep
    for k in ("espn_open", "close", "grades"):
        rec.pop(k, None)
    if rec.get("state") != "pre":
        _finish(rec)
        r = rec.get("result") or {}
        if rec.get("close") and r.get("hs") is not None:
            rec["grades"] = grade({"ml": rec["close"]["ml"]}, r["hs"], r["as"])
    elif keep:
        rec["espn_open"] = dict(ml=[keep[0][7], keep[0][8]])
    return True


def _base(sport, et, a, b):
    start = _iso(a.get("occurrence_datetime") or a.get("expected_expiration_time"))
    return dict(id=et, sport=sport, start=start, home=_player(a), away=_player(b), neutral=True,
                kalshi=dict(a=a["ticker"], b=b["ticker"]), open_t=_iso(a.get("open_time")))


def _result(a, b):
    ra, rb = a.get("result"), b.get("result")
    if ra == "yes" or rb == "no":
        return dict(hs=1.0, **{"as": 0.0})
    if rb == "yes" or ra == "no":
        return dict(hs=0.0, **{"as": 1.0})
    return None


def _finish(rec):
    if not rec.get("close") and rec.get("snaps"):
        last = rec["snaps"][-1]
        rec["close"] = dict(t=last[0], src="last Kalshi reading before the scheduled start", ml=[last[7], last[8]])
    if not rec.get("espn_open") and rec.get("snaps"):
        s0 = rec["snaps"][0]
        rec["espn_open"] = dict(ml=[s0[7], s0[8]])


def update(store, sport, now):
    """Every run: read every open match, take a reading if it hasn't started, close it once it has, and grade
    matches Kalshi settled in the last few days."""
    stamp = now.isoformat(timespec="minutes")
    n_new = n_moves = n_final = 0
    live = list(_pages("/markets", series_ticker=SERIES[sport], status="open"))
    for et, (a, b) in _pairs(live):
        base = _base(sport, et, a, b)
        if not base["start"]:
            continue
        rec, month = store.get(sport, et, base["start"])
        if rec is None:
            ot = a.get("open_time")
            fresh = ot and (now - parse_t(ot)).total_seconds() <= 25 * 60
            # first_seen before the first reading = Cukey watched this market open (see model.opened_at)
            rec = dict(snaps=[], first_seen=(parse_t(ot) - timedelta(minutes=1)).isoformat(timespec="minutes") if fresh else stamp)
            n_new += 1
        rec.update(base)
        begun = (rec.get("real_start") and parse_t(rec["real_start"]) <= now) or bool(rec.get("inplay_from"))   # ESPN (or the prices) say it started
        if not begun and parse_t(rec["start"]) - timedelta(minutes=CLOSE_BEFORE_MIN) > now:
            rec["state"], rec["detail"] = "pre", "Scheduled"
            r = _reading(a, b, _mx(sport))
            if r is not None:
                if not rec["snaps"] or rec["snaps"][-1][1:] != r:
                    rec["snaps"].append([stamp] + r)
                    n_moves += 1
                rec["checked"] = stamp
                if not rec.get("espn_open"):
                    rec["espn_open"] = dict(ml=[r[6], r[7]])
        else:
            rec["state"], rec["detail"] = ("in", "In progress") if begun or parse_t(rec["start"]) <= now else ("pre", "Closed for Cukey")
            _finish(rec)
        store.put(sport, rec, month)
    since = int((now - timedelta(days=3)).timestamp())
    done = list(_pages("/markets", series_ticker=SERIES[sport], status="settled", min_settled_ts=since))
    for et, (a, b) in _pairs(done):
        res = _result(a, b)
        base = _base(sport, et, a, b)
        if not res or not base["start"]:
            continue
        rec, month = store.get(sport, et, base["start"])
        if rec is None or rec.get("result"):
            continue
        rec.update(base)
        _finish(rec)
        rec.update(state="final", detail="Final", result=res)
        if rec.get("close"):
            rec["grades"] = grade({"ml": rec["close"]["ml"]}, res["hs"], res["as"])
        store.put(sport, rec, month)
        n_final += 1
    try:
        if sport in NO_ESPN:
            vs = trim_starts(store, sport, now - timedelta(days=2), now + timedelta(days=1))
        else:
            vs = verify_starts(store, sport, now - timedelta(days=2), now + timedelta(days=1))
    except Exception as e:                          # ESPN hiccup: try again next run
        vs = dict(error=str(e)[:80])
    return dict(games=len(live) // 2, new=n_new, moves=n_moves, finals=n_final, starts=vs)


# ---------- backfill: every settled match Kalshi has, with hourly prices ----------

def _candles(ticker, series, t0, t1, historical=False):
    path = (f"/historical/markets/{ticker}/candlesticks" if historical else f"/series/{series}/markets/{ticker}/candlesticks")
    try:
        d = _get(path, start_ts=t0, end_ts=t1, period_interval=60)
    except IOError:
        return None
    return d.get("candlesticks") or []


def _cv(o):
    o = o or {}
    v = o.get("close_dollars", o.get("close"))
    return float(v) if v is not None else None


def backfill(sport, store):
    series = SERIES[sport]
    n_clean = 0
    for g in store.all(sport):                      # tidy what's already stored (empty-book quotes, in-play closes)
        if g.get("snaps") and clean(g):
            store.put(sport, g)
            n_clean += 1
    store.flush()
    have = {g["id"] for g in store.all(sport) if g.get("snaps")}     # matches still without prices get fetched again
    mk = list(_pages("/markets", series_ticker=series, status="settled"))
    n_hist = 0
    hist = []
    try:      # older settled markets live in Kalshi's historical archive (if it ignores the series filter, stop early)
        cur, pages, misses = None, 0, 0
        while pages < 200:
            d = _get("/historical/markets", limit=1000, cursor=cur, series_ticker=series)
            got = [m for m in d.get("markets") or [] if m.get("event_ticker", "").startswith(series + "-")]
            hist += got
            misses = misses + 1 if not got else 0
            cur, pages = d.get("cursor"), pages + 1
            if not cur or misses >= 3:
                break
        n_hist = len(hist)
        mk += hist
    except IOError:
        pass
    hist_t = {m["ticker"] for m in hist}
    added = 0
    for et, (a, b) in _pairs({m["ticker"]: m for m in mk}.values()):
        if et in have:
            continue
        res = _result(a, b)
        base = _base(sport, et, a, b)
        if not res or not base["start"] or not a.get("open_time"):
            continue
        t0 = int(parse_t(a["open_time"]).timestamp())
        t1 = int(parse_t(base["start"]).timestamp())
        if t1 <= t0:
            continue
        cs = _candles(a["ticker"], series, t0, t1, a["ticker"] in hist_t)
        if cs is None and a["ticker"] not in hist_t:
            cs = _candles(a["ticker"], series, t0, t1, True)
        snaps = []
        cut = parse_t(base["start"]) - timedelta(minutes=CLOSE_BEFORE_MIN)
        for c in cs or []:
            ask, bid = _cv(c.get("yes_ask")), _cv(c.get("yes_bid"))
            if ask is None or bid is None:
                continue
            row = _row(ask, 1 - bid, _mx(sport))         # the other player's YES ask = 1 - this player's YES bid
            t = datetime.fromtimestamp(int(c["end_period_ts"]), timezone.utc).astimezone(ET)
            if row is None or t > cut:
                continue
            if not snaps or snaps[-1][1:] != row:
                snaps.append([t.isoformat(timespec="minutes")] + row)
        old, om = store.get(sport, et, base["start"])
        if old is not None:
            store.month(sport, om).pop(et, None)
            store.dirty.add((sport, om))
        rec = dict(base, snaps=snaps, backfilled=True, state="final", detail="Final", result=res,
                   first_seen=_iso(a.get("created_time")) if snaps else None)
        _finish(rec)
        if rec.get("close"):
            rec["grades"] = grade({"ml": rec["close"]["ml"]}, res["hs"], res["as"])
        store.put(sport, rec)
        added += 1
        if added % 200 == 0:
            store.flush()
            print(f"{sport}: {added} matches backfilled", flush=True)
    store.flush()
    vs = trim_starts(store, sport) if sport in NO_ESPN else verify_starts(store, sport)
    pts = attach_points(store, sport)
    hist = build_history(store, sport)
    return dict(settled_markets=len(mk), historical=n_hist, added=added, cleaned=n_clean, real_starts=vs, points=pts, history=hist)



# ---------- real start times (ESPN) ----------
# Kalshi's occurrence time is the scheduled slot; "after the previous match" can start well before it. ESPN's tennis
# scoreboard has each match's real start. Every price at or after the real start is dropped (in-play), so closes and
# lock decisions are pre-match only. A finished match ESPN can't confirm is left out of testing (unverified).
ESPN_TENNIS = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard?dates={d}"
INPLAY_BUFFER_MIN = 5


def _norm(name):
    import unicodedata
    n = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    n = "".join(ch if ch.isalpha() or ch == " " else " " for ch in n).split()
    return n[-1] if n else ""


def espn_matches(sport, d0, d1, step=1):
    """Every ESPN match (start time, player last names, status) for tournaments running between d0 and d1."""
    out, d = {}, d0
    while d <= d1:
        try:
            data = get(ESPN_TENNIS.format(tour=sport, d=d.strftime("%Y%m%d")))
        except IOError:
            data = {}
        for ev in data.get("events") or []:
            for gr in ev.get("groupings") or []:
                for c in gr.get("competitions") or []:
                    comps = c.get("competitors") or []
                    names = [_norm(((x.get("athlete") or {}).get("displayName")) or (x.get("athlete") or {}).get("shortName"))
                             for x in comps]
                    t = c.get("startDate") or c.get("date")
                    if len(names) == 2 and all(names) and t:
                        games, sets = {}, {}
                        for nm, x in zip(names, comps):          # games won per player, from the set scores
                            ls = x.get("linescores") or []
                            games[nm] = sum(float(l.get("value") or 0) for l in ls)
                            sets[nm] = len(ls)
                        out[c["id"]] = dict(t=parse_t(t).astimezone(ET), names=frozenset(names), games=games,
                                            state=((c.get("status") or {}).get("type") or {}).get("state"))
        d += timedelta(days=step)
    return list(out.values())


def _index(matches):
    ix = {}
    for m in matches:
        ix.setdefault(m["names"], []).append(m)
    return ix


def _find(ix, rec):
    key = frozenset([_norm(rec["home"].get("name") or rec["home"].get("short")), _norm(rec["away"].get("name") or rec["away"].get("short"))])
    st = parse_t(rec["start"])
    c = [m for m in ix.get(key, []) if abs((m["t"] - st).total_seconds()) <= 36 * 3600]
    return min(c, key=lambda m: abs((m["t"] - st).total_seconds())) if c else None


def apply_start(rec, m):
    """Use ESPN's real start: drop readings from it on, and re-set the open/close/grade. Returns True if changed."""
    real = m["t"].isoformat(timespec="minutes")
    gw = None
    if m["state"] == "post" and sum(m.get("games", {}).values()) > 0:
        h, a = _norm(rec["home"].get("name") or rec["home"].get("short")), _norm(rec["away"].get("name") or rec["away"].get("short"))
        if h in m["games"] and a in m["games"]:
            gw = [m["games"][h], m["games"][a]]
    if gw and rec.get("games_won") != gw:
        rec["games_won"] = gw                       # games won by each player (feeds the point-level ratings)
        changed_g = True
    else:
        changed_g = False
    changed = rec.get("real_start") != real or rec.get("unverified") or changed_g
    rec["real_start"] = real
    rec.pop("unverified", None)
    cut = (m["t"] - timedelta(minutes=INPLAY_BUFFER_MIN)).isoformat(timespec="minutes")
    s = rec.get("snaps") or []
    keep = [x for x in s if x[0] <= cut]
    if keep != s or changed:
        rec["snaps"] = keep
        for k in ("espn_open", "close", "grades"):
            rec.pop(k, None)
        if m["state"] in ("in", "post") or rec.get("state") != "pre":
            if m["state"] == "in" and rec.get("state") == "pre":
                rec["state"], rec["detail"] = "in", "In progress"
            _finish(rec)
            r = rec.get("result") or {}
            if rec.get("close") and r.get("hs") is not None:
                rec["grades"] = grade({"ml": rec["close"]["ml"]}, r["hs"], r["as"])
        elif keep:
            rec["espn_open"] = dict(ml=[keep[0][7], keep[0][8]])
        return True
    return False


def verify_starts(store, sport, d0=None, d1=None):
    """Match every stored match to ESPN's real start (whole history on the first run, then the last few days)."""
    games = store.all(sport)
    if not games:
        return dict(matched=0, unverified=0)
    t_lo = parse_t(min(g["start"] for g in games)) if d0 is None else d0
    t_hi = now_et() + timedelta(days=1) if d1 is None else d1
    ix = _index(espn_matches(sport, (t_lo - timedelta(days=3)).date(), t_hi.date()))
    n_ok = n_bad = 0
    lo, hi = t_lo.isoformat(), t_hi.isoformat()
    for g in games:
        if not (lo <= g["start"] <= hi):
            continue
        m = _find(ix, g)
        if m:
            if apply_start(g, m):
                store.put(sport, g)
            n_ok += 1
        elif g.get("state") == "final" and not g.get("real_start"):
            if not g.get("unverified") or g.get("close"):
                g["unverified"] = True                     # can't confirm it was pre-match: leave it out of testing
                g.pop("close", None)
                g.pop("grades", None)
                store.put(sport, g)
            n_bad += 1
    store.flush()
    return dict(matched=n_ok, unverified=n_bad)


# ---------- point-level stats (Jeff Sackmann's match files: serve points played / won) ----------
# Sackmann's own GitHub repos stopped answering (404) in late 2026; this public mirror carries the same files
# (CC BY-NC-SA 4.0), ATP tour + Challenger + qualifying and WTA tour + 125 + ITF, currently through early June 2026.
SACK = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/{tour}/{tour}_matches{kind}_{year}.csv"


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def sackmann(sport, years, all_rows=False):
    """Matches with serve stats: names, tournament start, total points won by each player.
    all_rows: also matches without serve stats (games won from the score), for rating warm-up."""
    import csv, io, urllib.request
    out = []
    tour = C.SPORTS.get(sport, {}).get("tour", sport)
    for y in years:
        for kind in ("", "_qual_chall", "_qual_itf") if tour == "atp" else ("", "_qual_itf"):
            url = SACK.format(tour=tour, kind=kind, year=y)
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    text = r.read().decode("utf-8", "ignore")
            except Exception:
                continue
            for row in csv.DictReader(io.StringIO(text)):
                wsv, w1, w2 = _int(row.get("w_svpt")), _int(row.get("w_1stWon")), _int(row.get("w_2ndWon"))
                lsv, l1, l2 = _int(row.get("l_svpt")), _int(row.get("l_1stWon")), _int(row.get("l_2ndWon"))
                if None in (wsv, w1, w2, lsv, l1, l2) or wsv + lsv < 20:
                    if all_rows:
                        g = _score_games(row.get("score"))
                        d = row.get("tourney_date") or ""
                        if g and row.get("winner_name") and row.get("loser_name") and len(d) == 8:
                            out.append(dict(w=row.get("winner_name"), l=row.get("loser_name"), d=f"{d[:4]}-{d[4:6]}-{d[6:]}",
                                            gw=g[0], gl=g[1], pw=None, pl=None, surface=(row.get("surface") or "").lower() or None, nostats=True))
                    continue
                wn, ln = _norm(row.get("winner_name")), _norm(row.get("loser_name"))
                d = row.get("tourney_date") or ""
                if not (wn and ln and len(d) == 8):
                    continue
                won_w = (w1 + w2) + (lsv - l1 - l2)        # points won = serve points won + return points won
                won_l = (l1 + l2) + (wsv - w1 - w2)
                out.append(dict(names=frozenset([wn, ln]), d0=datetime(int(d[:4]), int(d[4:6]), int(d[6:]), tzinfo=ET),
                                pts={wn: won_w, ln: won_l}, sv={wn: (w1 + w2, wsv), ln: (l1 + l2, lsv)},
                                w=row.get("winner_name"), l=row.get("loser_name"), surface=(row.get("surface") or "").lower() or None,
                                d=f"{d[:4]}-{d[4:6]}-{d[6:]}"))
    return out


def _score_games(score):
    """'6-4 3-6 7-6(5)' -> (winner games, loser games); None for walkovers / retirements with no games."""
    gw = gl = 0
    for part in (score or "").split():
        part = part.split("(")[0]
        if "-" not in part:
            continue
        a, b = part.split("-", 1)
        try:
            gw, gl = gw + int(a), gl + int(b)
        except ValueError:
            continue
    return (gw, gl) if gw + gl > 0 else None


def attach_points(store, sport):
    """Add serve/return point totals to every stored match Sackmann's files cover (matched by players + week)."""
    games = store.all(sport)
    if not games:
        return dict(points=0)
    ys = sorted({int(g["start"][:4]) for g in games})
    rows = sackmann(sport, list(range(ys[0] - 3, ys[-1] + 1)))
    hist = [dict(d=r["d"], w=r["w"], l=r["l"], pw=r["pts"][_norm(r["w"])], pl=r["pts"][_norm(r["l"])],
                 surface=r["surface"] if r["surface"] in ("hard", "clay", "grass") else ("hard" if r["surface"] == "carpet" else None))
            for r in rows if r["w"] and r["l"]]
    del hist                                         # the warm-up file is written by build_history
    ix = {}
    for r in rows:
        ix.setdefault(r["names"], []).append(r)
    n = 0
    for g in games:
        h, a = _norm(g["home"].get("name") or g["home"].get("short")), _norm(g["away"].get("name") or g["away"].get("short"))
        st = parse_t(g["start"])
        c = [r for r in ix.get(frozenset([h, a]), []) if -1 <= (st - r["d0"]).days <= 16]
        if not c:
            continue
        r = min(c, key=lambda r: abs((st - r["d0"]).days))
        pw = [r["pts"][h], r["pts"][a]]
        sv = [list(r["sv"][h]), list(r["sv"][a])]
        if g.get("points_won") != pw:
            g["points_won"], g["serve"] = pw, sv
            store.put(sport, g)
            n += 1
    store.flush()
    return dict(sackmann_rows=len(rows), points=n)


# ---------- rating warm-up history from ESPN (results + set scores, no odds) ----------
def espn_history(sport, d0, d1):
    """Every finished ESPN match between d0 and d1: date, winner / loser full names, games won by each."""
    out, d = {}, d0
    while d <= d1:
        try:
            data = get(ESPN_TENNIS.format(tour=sport, d=d.strftime("%Y%m%d")))
        except IOError:
            data = {}
        for ev in data.get("events") or []:
            for gr in ev.get("groupings") or []:
                for c in gr.get("competitions") or []:
                    if ((c.get("status") or {}).get("type") or {}).get("state") != "post":
                        continue
                    cs = c.get("competitors") or []
                    if len(cs) != 2:
                        continue
                    nm = [((x.get("athlete") or {}).get("displayName")) for x in cs]
                    gw = [sum(float(l.get("value") or 0) for l in (x.get("linescores") or [])) for x in cs]
                    win = [bool(x.get("winner")) for x in cs]
                    t = c.get("startDate") or c.get("date")
                    if not all(nm) or not t or sum(win) != 1:
                        continue
                    i = 0 if win[0] else 1
                    out[c["id"]] = dict(d=parse_t(t).astimezone(ET).strftime("%Y-%m-%d"), w=nm[i], l=nm[1 - i],
                                        gw=gw[i], gl=gw[1 - i], pw=None, pl=None, surface=None)
        d += timedelta(days=1)
    return list(out.values())


# ---------- start times without ESPN (Challenger / WTA 125): the prices give it away ----------
# Kalshi's time is the scheduled slot; matches "after the previous one" often start earlier. Pre-match prices drift;
# once a match is live they jump with every break. Within 8 hours of the scheduled time, the first 15-minute (or hourly)
# step where the win % moves 10+ points is taken as the start: that reading and everything after it are dropped, so
# the close is always pre-match. A real pre-match shock (a withdrawal rumor) gets cut the same way - the safe side.
JUMP = 0.10
TRIM_WINDOW_H = 8


def _ph(x):
    pa, pb = _am2p(x[7]), _am2p(x[8])
    return pa / (pa + pb) if pa + pb else None


def trim_starts(store, sport, d0=None, d1=None):
    n_cut = n_seen = 0
    lo_s = d0.isoformat() if d0 else None
    hi_s = d1.isoformat() if d1 else None
    for g in store.all(sport):
        if (lo_s and g["start"] < lo_s) or (hi_s and g["start"] > hi_s):
            continue
        s = g.get("snaps") or []
        if len(s) < 2:
            continue
        n_seen += 1
        win = (parse_t(g["start"]) - timedelta(hours=TRIM_WINDOW_H)).isoformat(timespec="minutes")
        cut = None
        for i in range(1, len(s)):
            if s[i][0] < win:
                continue
            a, b = _ph(s[i - 1]), _ph(s[i])
            if a is not None and b is not None and abs(b - a) >= JUMP:
                cut = i
                break
        if cut is None:
            continue
        g["inplay_from"] = s[cut][0]
        g["snaps"] = s[:cut]
        for k in ("espn_open", "close", "grades"):
            g.pop(k, None)
        if g.get("state") != "pre":
            _finish(g)
            r = g.get("result") or {}
            if g.get("close") and r.get("hs") is not None:
                g["grades"] = grade({"ml": g["close"]["ml"]}, r["hs"], r["as"])
        else:
            g["state"], g["detail"] = "in", "In progress (price jump)"
            if g["snaps"]:
                g["espn_open"] = dict(ml=[g["snaps"][0][7], g["snaps"][0][8]])
                _finish(g)
        store.put(sport, g)
        n_cut += 1
    store.flush()
    return dict(checked=n_seen, cut_at_jump=n_cut)


def _sack_history(store, sport, years_back):
    """Challenger / WTA 125 warm-up: every Sackmann match (tour, Challenger, qualifying, ITF) before Kalshi's first."""
    games = store.all(sport)
    if not games:
        return dict(history=0)
    first = parse_t(min(g["start"] for g in games))
    d0 = (first - timedelta(days=365 * years_back)).date()
    rows = []
    for r in sackmann(sport, list(range(d0.year, first.year + 1)), all_rows=True):
        sf = r.get("surface")
        sf = "hard" if sf == "carpet" else sf if sf in ("hard", "clay", "grass") else None
        if r.get("nostats"):
            row = dict(d=r["d"], w=r["w"], l=r["l"], gw=r["gw"], gl=r["gl"], pw=None, pl=None, surface=sf)
        else:
            row = dict(d=r["d"], w=r["w"], l=r["l"], gw=None, gl=None, pw=r["pts"][_norm(r["w"])], pl=r["pts"][_norm(r["l"])], surface=sf)
        if d0.isoformat() <= row["d"] < first.date().isoformat():
            rows.append(row)
    with open(os.path.join(C.DATA, f"tennis_history_{sport}.json"), "w") as f:
        json.dump(sorted(rows, key=lambda h: h["d"]), f, separators=(",", ":"))
    return dict(history=len(rows), with_points=sum(1 for r in rows if r["pw"] is not None))


def build_history(store, sport, years_back=3):
    """Warm-up file for the ratings: ESPN results (games won) for the years before Kalshi's first match, plus
    Sackmann's point stats where his files have them. Saved to data/tennis_history_<sport>.json."""
    if sport in NO_ESPN:
        return _sack_history(store, sport, years_back)
    games = store.all(sport)
    if not games:
        return dict(history=0)
    first = parse_t(min(g["start"] for g in games))
    d0 = (first - timedelta(days=365 * years_back)).date()
    rows = espn_history(sport, d0, first.date())
    try:
        sk = sackmann(sport, list(range(d0.year, first.year + 1)))
    except Exception:
        sk = []
    pts = {(r["d"][:7], _norm(r["w"]), _norm(r["l"])): r for r in sk}
    n_pts = 0
    for r in rows:                                  # add Sackmann points where the same players met that month
        k = (r["d"][:7], _norm(r["w"]), _norm(r["l"]))
        if k in pts:
            r["pw"], r["pl"] = pts[k]["pts"][_norm(r["w"])], pts[k]["pts"][_norm(r["l"])]
            n_pts += 1
    with open(os.path.join(C.DATA, f"tennis_history_{sport}.json"), "w") as f:
        json.dump(sorted(rows, key=lambda h: h["d"]), f, separators=(",", ":"))
    return dict(history=len(rows), with_points=n_pts, sackmann_rows=len(sk))

if __name__ == "__main__":
    st = Store()
    for sp in [s for s in sys.argv[1:] if s in SERIES] or list(SERIES):
        print(sp, backfill(sp, st), flush=True)
