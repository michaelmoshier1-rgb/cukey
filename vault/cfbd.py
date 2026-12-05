"""CollegeFootballData.com (free API key): historical college football lines, used to fill games ESPN has no
DraftKings line for. Opening + closing spread and total, closing moneyline. Spread/total prices aren't given, so
-110 both ways is assumed. ESPN's own DraftKings lines are never overwritten.

Needs a free key from https://collegefootballdata.com/key saved as the repo secret CFBD_KEY."""
import json, os, urllib.parse, urllib.request

from .espn import fix_spread_sign

API = "https://api.collegefootballdata.com/lines"
PREF = ["draftkings", "espn bet", "espnbet", "bovada", "caesars", "consensus"]


def key():
    return os.environ.get("CFBD_KEY", "").strip()


def lines(year, season_type):
    q = urllib.parse.urlencode({"year": year, "seasonType": season_type})
    req = urllib.request.Request(f"{API}?{q}", headers={"Authorization": f"Bearer {key()}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def pick(game):
    ls = [l for l in game.get("lines") or [] if l.get("spread") is not None or l.get("overUnder") is not None]
    if not ls:
        return None
    rank = lambda l: next((i for i, p in enumerate(PREF) if p in str(l.get("provider") or "").lower()), len(PREF))
    return sorted(ls, key=rank)[0]


def as_lines(l):
    """-> (open, close) in Cukey's format. CFBD spreads are the home team's number."""
    num = lambda v: float(v) if v is not None and str(v).strip() not in ("", "null") else None
    sp, spo, tt, tto = num(l.get("spread")), num(l.get("spreadOpen")), num(l.get("overUnder")), num(l.get("overUnderOpen"))
    mh, ma = num(l.get("homeMoneyline")), num(l.get("awayMoneyline"))
    ml = [mh, ma] if mh and ma else None
    op, cl = {}, {}
    if spo is not None or sp is not None:
        op["spread"] = fix_spread_sign([spo if spo is not None else sp, -110.0, -110.0], ml)
    if sp is not None:
        cl["spread"] = fix_spread_sign([sp, -110.0, -110.0], ml)
    if tto is not None or tt is not None:
        op["total"] = [tto if tto is not None else tt, -110.0, -110.0]
    if tt is not None:
        cl["total"] = [tt, -110.0, -110.0]
    if ml:
        cl["ml"] = ml
    return op, cl


def fill(store, years):
    """Fill NCAAF games that have a result but no line. Returns (games matched, games filled)."""
    from .store import grade
    if not key():
        print("cfbd: no CFBD_KEY secret set, skipping", flush=True)
        return 0, 0
    games = {g["id"]: g for g in store.all("ncaaf")}
    matched = filled = 0
    for y in years:
        for st in ("regular", "postseason"):
            try:
                data = lines(y, st)
            except Exception as e:
                print(f"cfbd {y} {st}: {e}", flush=True)
                continue
            for cg in data:
                g = games.get(str(cg.get("id")))
                if not g:
                    continue
                matched += 1
                if (g.get("close") or {}).get("spread") or (g.get("close") or {}).get("total"):
                    continue                        # ESPN already had DraftKings: keep it
                l = pick(cg)
                if not l:
                    continue
                op, cl = as_lines(l)
                if not cl:
                    continue
                g["espn_open"], g["espn_close"] = op, cl
                g["close"] = dict(t=None, src=f"CollegeFootballData ({l.get('provider')})", **cl)
                g["lines_src"] = "cfbd"
                r = g.get("result") or {}
                if r.get("hs") is not None:
                    g["grades"] = grade(cl, r["hs"], r["as"])
                store.put("ncaaf", g)
                filled += 1
    store.flush()
    return matched, filled
