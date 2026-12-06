"""Game records: one JSON file per sport per month (by game start, ET).

A game record:
  id, sport, start, home/away {id, abbr, name, short, logo}, neutral, state, detail
  espn_open   DraftKings opening line as ESPN reports it   {spread:[L, home_price, away_price], total:[T, over, under], ml:[home, away]}
  snaps       every 15-min reading where something changed: [time, L, hp, ap, T, op, up, mlh, mla]
  checked     last time we read the line (so "unchanged since" is known)
  close       last pre-tip reading {t, spread, total, ml, src}
  espn_close  DraftKings close from the final box score (backup / cross-check)
  result      {hs, as}    grades {spread: home|away|push, total: over|under|push, ml: home|away|push}
"""
import glob, os

from . import config as C
from .util import load, parse_t, save

GAMES = os.path.join(C.DATA, "games")
SNAP_KEYS = ("t", "L", "hp", "ap", "T", "op", "up", "mlh", "mla")


class Store:
    def __init__(self):
        self.files = {}     # (sport, month) -> {gid: game}
        self.dirty = set()

    def _path(self, sport, month):
        return os.path.join(GAMES, sport, f"{month}.json")

    def month(self, sport, month):
        k = (sport, month)
        if k not in self.files:
            self.files[k] = load(self._path(sport, month), {})
        return self.files[k]

    def get(self, sport, gid, start):
        m = parse_t(start).strftime("%Y-%m")
        g = self.month(sport, m).get(gid)
        if g is None:   # a game can move months if it's rescheduled: look in the neighbors
            for (s, mm), d in self.files.items():
                if s == sport and gid in d:
                    return d[gid], mm
        return g, m

    def put(self, sport, g, old_month=None):
        m = parse_t(g["start"]).strftime("%Y-%m")
        if old_month and old_month != m:
            self.month(sport, old_month).pop(g["id"], None)
            self.dirty.add((sport, old_month))
        self.month(sport, m)[g["id"]] = g
        self.dirty.add((sport, m))

    def all(self, sport):
        for p in sorted(glob.glob(os.path.join(GAMES, sport, "*.json"))):
            self.month(sport, os.path.basename(p)[:-5])
        out = []
        for (s, m), d in sorted(self.files.items()):
            if s == sport:
                out += list(d.values())
        return out

    def flush(self):
        for k in sorted(self.dirty):
            save(self._path(*k), self.files[k])
        self.dirty.clear()


def reading(odds):
    """One snapshot row (without time) from parsed odds, or None if there's no line at all."""
    if not odds:
        return None
    sp = (odds.get("spread") or {}).get("cur") or [None, None, None]
    tt = (odds.get("total") or {}).get("cur") or [None, None, None]
    ml = (odds.get("ml") or {}).get("cur") or [None, None]
    row = [sp[0], sp[1], sp[2], tt[0], tt[1], tt[2], ml[0], ml[1]]
    if len(ml) > 2 and ml[2] is not None:
        row.append(ml[2])                           # soccer: the draw price
    return row if any(v is not None for v in row) else None


def snap_dict(s):
    return dict(zip(SNAP_KEYS, s))


def as_lines(row):
    """snapshot row (with or without time) -> {spread:[..], total:[..], ml:[..]}"""
    r = row[1:] if isinstance(row[0], str) else row
    out = {}
    if r[0] is not None:
        out["spread"] = [r[0], r[1], r[2]]
    if r[3] is not None:
        out["total"] = [r[3], r[4], r[5]]
    if r[6] is not None and r[7] is not None:
        out["ml"] = [r[6], r[7]] + ([r[8]] if len(r) > 8 and r[8] is not None else [])
    return out


def repair_signs(store, sports):
    """One time: fix stored spreads ESPN reported with the sign flipped (see espn.fix_spread_sign); regrade them."""
    from .espn import fix_spread_sign
    n = 0
    for sp in sports:
        for g in store.all(sp):
            ch = False
            for src in ("espn_open", "espn_close", "close"):
                o = g.get(src) or {}
                if o.get("spread") and o.get("ml"):
                    f = fix_spread_sign(o["spread"], o["ml"])
                    if f is not o["spread"]:
                        o["spread"], ch = f, True
            if ch:
                r = g.get("result") or {}
                if r.get("hs") is not None and g.get("close"):
                    g["grades"] = grade({k: v for k, v in g["close"].items() if k in ("spread", "total", "ml")}, r["hs"], r["as"])
                store.put(sp, g)
                n += 1
    store.flush()
    return n


def grade(lines, hs, as_):
    out = {}
    if "spread" in lines:
        v = (hs - as_) + lines["spread"][0]
        out["spread"] = "home" if v > 0 else "away" if v < 0 else "push"
    if "total" in lines:
        v = (hs + as_) - lines["total"][0]
        out["total"] = "over" if v > 0 else "under" if v < 0 else "push"
    out["ml"] = "home" if hs > as_ else "away" if as_ > hs else ("draw" if len(lines.get("ml") or []) > 2 else "push")
    return out
