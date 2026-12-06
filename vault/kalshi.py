"""ATP and WTA match-winner prices from Kalshi (public market data, no key), stored like every other game.

Kalshi lists each match as an event with one YES/NO market per player ("Alcaraz wins"). Cukey reads each player's
YES ask (the price you'd pay) every 15 minutes and stores it as an American moneyline, so tennis sits in the same
format as everything else: 0.62 -> -163, 0.40 -> +150. Prices are before Kalshi's trading fee.

A match record matches the team-sport layout:
  home = the first player in Kalshi's listing, away = the other (always neutral), start = Kalshi's scheduled time
  snaps [t, None x6, ml_home, ml_away]   close = last reading before the scheduled start   result {hs, as} = 1/0
Backfill: every settled match Kalshi has listed, with hourly prices from open to start (Kalshi candlesticks)."""
import sys, time, urllib.parse
from datetime import datetime, timedelta, timezone

from . import config as C
from .espn import get
from .store import Store, grade
from .util import ET, now_et, parse_t

API = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = {"atp": "KXATPMATCH", "wta": "KXWTAMATCH"}
PAUSE = 0.07          # stay well under Kalshi's public rate limit
MAX_OVERROUND = 1.06  # both players' asks must add up to 106% or less: a real two-sided market, not an empty book
CLOSE_BEFORE_MIN = 30 # the close is the last reading at least this long before the scheduled start (no in-play prices)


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


def _liquid(pa, pb):
    """Both asks present and the book tight enough to be a real price (newly listed markets often show 93c/93c)."""
    try:
        pa, pb = float(pa), float(pb)
    except (TypeError, ValueError):
        return False
    return 0.005 < pa < 0.995 and 0.005 < pb < 0.995 and pa + pb <= MAX_OVERROUND


def _row(pa, pb):
    return [None, None, None, None, None, None, p2am(pa), p2am(pb)] if _liquid(pa, pb) else None


def _reading(a, b):
    """[None x6, ml_a, ml_b] from each player's YES ask, or None if the market isn't a real two-sided price yet."""
    return _row(a.get("yes_ask_dollars"), b.get("yes_ask_dollars"))


def _am2p(x):
    return -x / (-x + 100) if x < 0 else 100 / (x + 100)


def clean(rec):
    """Drop stored readings that weren't a real market (empty book) or came too close to the start; reset the
    open/close/grade from what's left. Returns True if anything changed."""
    s = rec.get("snaps") or []
    cut = (parse_t(rec["start"]) - timedelta(minutes=CLOSE_BEFORE_MIN)).isoformat(timespec="minutes")
    keep = [x for x in s if x[7] is not None and x[8] is not None and _am2p(x[7]) + _am2p(x[8]) <= MAX_OVERROUND + 0.005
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
        begun = rec.get("real_start") and parse_t(rec["real_start"]) <= now      # ESPN says it already started
        if not begun and parse_t(rec["start"]) - timedelta(minutes=CLOSE_BEFORE_MIN) > now:
            rec["state"], rec["detail"] = "pre", "Scheduled"
            r = _reading(a, b)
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
            row = _row(ask, 1 - bid)                     # the other player's YES ask = 1 - this player's YES bid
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
    vs = verify_starts(store, sport)
    return dict(settled_markets=len(mk), historical=n_hist, added=added, cleaned=n_clean, real_starts=vs)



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
                    names = [_norm(((x.get("athlete") or {}).get("displayName")) or (x.get("athlete") or {}).get("shortName"))
                             for x in c.get("competitors") or []]
                    t = c.get("startDate") or c.get("date")
                    if len(names) == 2 and all(names) and t:
                        out[c["id"]] = dict(t=parse_t(t).astimezone(ET), names=frozenset(names),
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
    changed = rec.get("real_start") != real or rec.get("unverified")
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

if __name__ == "__main__":
    st = Store()
    for sp in [s for s in sys.argv[1:] if s in SERIES] or list(SERIES):
        print(sp, backfill(sp, st), flush=True)
